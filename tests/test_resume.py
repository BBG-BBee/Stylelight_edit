import glob
import json
import os
import pickle

import numpy as np
import pytest
import torch

import dnnlib
from conftest import TINY_CHANNELS
from skylibs import ezexr
from training import training_loop

BATCH = 4
pytestmark = pytest.mark.slow


def small_grid(training_set, random_seed=0):
    samples = [training_set[i] for i in range(4)]
    return (2, 2), np.stack([s[0] for s in samples]), np.stack([s[1] for s in samples])


@pytest.fixture
def run_loop(tmp_path, monkeypatch):
    monkeypatch.setattr(training_loop, 'setup_snapshot_image_grid', small_grid)
    data = tmp_path / 'data'
    data.mkdir()
    rng = np.random.RandomState(0)
    for i in range(8):
        ezexr.imwrite(str(data / f'{i}.exr'), rng.uniform(1, 100, size=(64, 128, 3)).astype(np.float32), pixeltype='FLOAT')

    def run(name, total_nimg, resume_pkl=None):
        run_dir = tmp_path / name
        run_dir.mkdir()
        channels = {r: c for r, c in TINY_CHANNELS.items() if r <= 64}
        training_loop.training_loop(
            run_dir=str(run_dir),
            training_set_kwargs=dnnlib.EasyDict(class_name='training.dataset.HDRPhysicalDataset', path=str(data), target_height=64, target_width=128, use_labels=False, max_size=None, xflip=False),
            data_loader_kwargs=dnnlib.EasyDict(pin_memory=False, num_workers=0),
            G_kwargs=dnnlib.EasyDict(class_name='training.networks.Generator', z_dim=32, w_dim=32, mapping_kwargs=dnnlib.EasyDict(num_layers=2),
                                     synthesis_kwargs=dnnlib.EasyDict(num_fp16_res=0, conv_clamp=None, hdr_mode=True, output_scale=10.0, channels_dict=channels)),
            D_kwargs=dnnlib.EasyDict(class_name='training.networks.Discriminator', num_fp16_res=0, conv_clamp=None, channels_dict=channels, epilogue_kwargs=dnnlib.EasyDict(mbstd_group_size=4)),
            G_opt_kwargs=dnnlib.EasyDict(class_name='torch.optim.Adam', lr=0.002, betas=[0, 0.99], eps=1e-8),
            D_opt_kwargs=dnnlib.EasyDict(class_name='torch.optim.Adam', lr=0.002, betas=[0, 0.99], eps=1e-8),
            loss_kwargs=dnnlib.EasyDict(class_name='training.loss.StyleGAN2Loss', r1_gamma=1.0, pl_batch_shrink=1),
            batch_size=BATCH, batch_gpu=BATCH, total_kimg=total_nimg / 1000, kimg_per_tick=BATCH * 2 / 1000,
            image_snapshot_ticks=None, network_snapshot_ticks=1, resume_pkl=resume_pkl, cudnn_benchmark=False, random_seed=1,
        )
        return str(run_dir)
    return run


def latest_snapshot(run_dir):
    return sorted(glob.glob(os.path.join(run_dir, 'network-snapshot-*.pkl')))[-1]


def optimizer_steps(run_dir):
    state = torch.load(os.path.join(run_dir, 'latest-state.pt'), map_location='cpu', weights_only=True)
    return state['cur_nimg'], float(next(iter(state['G']['state'].values()))['step']), float(next(iter(state['D']['state'].values()))['step'])


def test_resume_restores_progress_weights_and_optimizer(run_loop):
    first = run_loop('first', 16)
    snapshot = latest_snapshot(first)
    with open(snapshot, 'rb') as f:
        data = pickle.load(f)
    assert data['cur_nimg'] == 16
    assert data['batch_idx'] == 4
    assert data['cur_tick'] >= 1
    nimg, g_steps, d_steps = optimizer_steps(first)
    assert nimg == 16 and g_steps > 0 and d_steps > 0

    second = run_loop('second', 32, resume_pkl=snapshot)
    with open(latest_snapshot(second), 'rb') as f:
        resumed = pickle.load(f)
    assert resumed['cur_nimg'] == 32
    assert resumed['batch_idx'] == 8
    assert resumed['cur_tick'] > data['cur_tick']

    # 옵티마이저 스텝 수가 처음부터가 아니라 이어서 늘어납니다.
    nimg2, g_steps2, d_steps2 = optimizer_steps(second)
    assert nimg2 == 32 and g_steps2 > g_steps and d_steps2 > d_steps

    with open(os.path.join(second, 'stats.jsonl')) as f:
        stats = [json.loads(line) for line in f]
    assert min(line['Progress/kimg']['mean'] for line in stats) > 0.016

    # 재개 직후 틱에 실행되지 않은 정규화 단계(Dreg)는 시간을 보고하지 않고, 실행된 단계는 보고합니다.
    assert stats[0]['Timing/Dreg']['num'] == 0
    if torch.cuda.is_available():
        assert stats[0]['Timing/Gmain']['num'] == 1 and stats[0]['Timing/Gmain']['mean'] > 0


def test_resume_ignores_state_from_other_snapshot(run_loop, capfd):
    first = run_loop('first', 16)
    snapshot = latest_snapshot(first)
    state_path = os.path.join(first, 'latest-state.pt')
    state = torch.load(state_path, map_location='cpu', weights_only=True)
    state['cur_nimg'] = 999
    torch.save(state, state_path)
    second = run_loop('second', 24, resume_pkl=snapshot)
    assert '옵티마이저 상태를 복원하지 않습니다' in capfd.readouterr().out
    _nimg, g_steps, _d_steps = optimizer_steps(second)
    assert g_steps < float(next(iter(state['G']['state'].values()))['step']) + 1
