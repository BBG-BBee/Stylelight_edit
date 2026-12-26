import glob
import json
import os
import pickle

import click
import numpy as np
import pytest
import torch

import train_stage2
from conftest import make_D, make_G
from precompute_inversion import precompute
from skylibs import ezexr
from training import training_loop
from training.s2r_adapter import merge_adapter_weights

pytestmark = pytest.mark.slow


def small_grid(training_set, random_seed=0):
    samples = [training_set[i] for i in range(4)]
    return (2, 2), np.stack([s[0] for s in samples]), np.stack([s[1] for s in samples])


@pytest.fixture
def stage2_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(training_loop, 'setup_snapshot_image_grid', small_grid)
    data = tmp_path / 'laval'
    data.mkdir()
    rng = np.random.RandomState(0)
    names = [f'a{i}.exr' for i in range(8)]
    for name in names:
        image = rng.uniform(1, 50, size=(64, 128, 3)).astype(np.float32)
        image[10:14, 40:50] = 800.0
        image[56:] = 0  # 바닥 결손
        ezexr.imwrite(str(data / name), image, pixeltype='FLOAT')
    split = tmp_path / 'split.json'
    split.write_text(json.dumps(dict(train=names[:6], val=names[6:], test=[], test_selected=[])))

    G = make_G(res=64).eval().requires_grad_(False)
    snapshot = tmp_path / 'stage1.pkl'
    with open(snapshot, 'wb') as f:
        pickle.dump(dict(G=G, D=make_D(res=64), G_ema=G, training_set_kwargs=None, augment_pipe=None), f)

    pairs_dir = tmp_path / 'pairs'
    precompute(str(snapshot), str(data), str(split), ['train', 'val'], str(pairs_dir), batch=4, steps=2, lambda_struct=0, device=torch.device('cpu'))
    return dict(stage1_ckpt=str(snapshot), data=str(data), pairs=str(pairs_dir / 'pairs.npz'), split=str(split))


def run_stage2(inputs, run_dir, total_nimg, resume=None):
    # train_stage2의 설정 경로를 그대로 사용합니다.
    _desc, args = train_stage2.setup_stage2_training_kwargs(snap=1, metrics=['physval'], batch=4, batch_gpu=2, adapter_r2=8, workers=0, resume=resume, **inputs)
    args.total_kimg = total_nimg / 1000
    args.kimg_per_tick = 8 / 1000
    args.cudnn_benchmark = False
    args.data_loader_kwargs.pin_memory = False
    args.run_dir = str(run_dir)
    os.makedirs(run_dir)
    training_loop.training_loop(rank=0, **args)
    return sorted(glob.glob(os.path.join(run_dir, 'network-snapshot-*.pkl')))[-1]


def test_pair_w_radius_is_applied_recorded_and_not_mixed(stage2_inputs, tmp_path):
    inputs = {key: stage2_inputs[key] for key in ('stage1_ckpt', 'data', 'split')}
    options = dict(batch=4, steps=10, lambda_struct=0, limit=4, device=torch.device('cpu'))
    limited = precompute(*inputs.values(), ['train'], str(tmp_path / 'limited'), w_radius=0.01, **options)
    free = precompute(*inputs.values(), ['train'], str(tmp_path / 'free'), w_radius=100.0, **options)
    assert limited['w_radius'] == 0.01 and limited['w_at_limit'] == 1.0 and limited['w_distance_median'] <= 0.0101
    assert free['w_at_limit'] == 0.0 and free['w_distance_median'] > 0.01
    with pytest.raises(click.ClickException, match='w_radius'):
        precompute(*inputs.values(), ['train'], str(tmp_path / 'limited'), w_radius=100.0, **options)


def test_pairs_outside_of_this_run_are_kept_and_settings_are_not_mixed(stage2_inputs, tmp_path):
    inputs = [stage2_inputs[key] for key in ('stage1_ckpt', 'data', 'split')]
    outdir = str(tmp_path / 'kept')
    options = dict(batch=4, steps=2, lambda_struct=0, device=torch.device('cpu'))
    precompute(*inputs, ['train', 'val'], outdir, **options)
    with np.load(os.path.join(outdir, 'pairs.npz')) as f:
        before = {key: f[key] for key in f.files}
    for subsets, limit in ((['val'], None), (['train'], 2)):
        assert precompute(*inputs, subsets, outdir, limit=limit, **options)['num_pairs'] == 8
        with np.load(os.path.join(outdir, 'pairs.npz')) as f:
            assert all(np.array_equal(f[key], before[key]) for key in before)
    for changes in (dict(steps=3), dict(seed=1), dict(yaw_search=2), dict(restarts=2), dict(lambda_struct=1.0), dict(exposure_align=False)):
        with pytest.raises(click.ClickException, match=next(iter(changes))):
            precompute(*inputs, ['train'], outdir, **dict(options, **changes))


def test_stage2_batch_gpu_defaults_to_four(stage2_inputs):
    _desc, args = train_stage2.setup_stage2_training_kwargs(batch=8, **stage2_inputs)
    assert args.batch_gpu == 4


def test_stage2_trains_only_adapters_then_merges_and_resumes(stage2_inputs, tmp_path, capfd):
    snapshot = run_stage2(stage2_inputs, tmp_path / 'run', 16)
    with open(snapshot, 'rb') as f:
        data = pickle.load(f)
    with open(stage2_inputs['stage1_ckpt'], 'rb') as f:
        stage1 = pickle.load(f)['G_ema']
    assert data['cur_nimg'] == 16

    # 원본 파라미터는 그대로이고 어댑터만 변합니다.
    original = dict(stage1.named_parameters())
    changed = 0
    for module in (data['G'], data['G_ema']):
        for name, param in module.named_parameters():
            if 'adapter_up' in name:
                changed += int(param.abs().sum() > 0)  # 0으로 초기화되므로 학습되면 0이 아니게 됩니다.
            elif 'adapter_' not in name and '.scale' not in name:
                assert torch.equal(param.cpu(), original[name.replace('.original', '')].cpu()), name
    assert changed > 0

    # 병합해도 출력이 같습니다.
    G = data['G'].cpu()
    ws = G.mapping(torch.randn(2, G.z_dim), None)
    merged = merge_adapter_weights(G)
    a = G.synthesis(ws, noise_mode='const')
    b = merged.synthesis(ws, noise_mode='const')
    assert ((a - b).abs().mean() / a.abs().mean()) <= 1e-4

    with open(os.path.dirname(snapshot) + '/metric-physval.jsonl') as f:
        results = json.loads(f.readline())['results']
    assert results['physval_delta_ev'] >= 0

    assert 'Stage 2 loss: phys ' in capfd.readouterr().out
    resumed = run_stage2(stage2_inputs, tmp_path / 'resumed', 24, resume=snapshot)
    assert '옵티마이저 상태를 복원하지 않습니다' not in capfd.readouterr().out
    with open(resumed, 'rb') as f:
        data2 = pickle.load(f)
    assert data2['cur_nimg'] == 24
    assert data2['batch_idx'] == 6


def test_stage2_refuses_pairs_from_other_checkpoint(stage2_inputs, tmp_path):
    meta_path = os.path.join(os.path.dirname(stage2_inputs['pairs']), 'pairs_meta.json')
    with open(meta_path) as f:
        meta = json.load(f)
    meta['stage1_sha1'] = 'different'
    with open(meta_path, 'w') as f:
        json.dump(meta, f)
    with pytest.raises(train_stage2.UserError):
        train_stage2.setup_stage2_training_kwargs(workers=0, **stage2_inputs)
