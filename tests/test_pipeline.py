import copy
import csv
import json
import math
import pickle

import numpy as np
import pytest
import torch

from conftest import make_D, make_G
from evaluate_physical import aggregate, evaluate, summarize_dgp
from inference.super_resolution import HDRUpscaler
from inference.tta import default_tta_augmentations, run_tta
from inference.validation_pipeline import FISHEYE_VIEW, ValidationPipeline
from metrics.physical_metrics import PhysicalMetrics
from skylibs import ezexr
from training.projectors import w_projector
from training.s2r_adapter import apply_s2r_adapter_to_generator, get_adapter_scales, get_s2r_adapter_parameters
from training.tta_augment import FlipAug, IdentityAug, PermAug, WBAug
from utils.hdr_utils import read_hdr_cdm2, read_radiance_view


def adapted_G(res=64):
    torch.manual_seed(0)
    G = make_G(res=res).eval().requires_grad_(False)
    apply_s2r_adapter_to_generator(G, r1=1, r2=8)
    return G


def write_snapshot(path, G):
    with open(path, 'wb') as f:
        pickle.dump(dict(G=G, D=make_D(res=64), G_ema=G, training_set_kwargs=None, augment_pipe=None), f)


def direction_pano(H, az, el):
    """(az, el) 방향의 한 점만 밝은 ERP (1, 3, H, 2H)"""
    pano = torch.zeros(1, 3, H, 2 * H)
    col = int((az / (2 * math.pi) + 0.5) * 2 * H)
    row = int((0.5 - el / math.pi) * H)
    pano[..., max(row - 1, 0):row + 2, col - 1:col + 2] = 1.0
    return pano


def centroid(image):
    lum = image[0, 0]
    H, W = lum.shape
    y, x = torch.meshgrid((torch.arange(H) + 0.5) / H * 2 - 1, (torch.arange(W) + 0.5) / W * 2 - 1, indexing='ij')
    return float((lum * x).sum() / lum.sum()), float((lum * y).sum() / lum.sum())


@pytest.fixture(scope='module')
def pipeline():
    return ValidationPipeline(make_G(res=64), HDRUpscaler(mode='none'), device='cpu')


# ---- 기하

@pytest.mark.parametrize('az_deg,el_deg', [(0, 0), (40, 0), (-40, 0), (0, 40), (0, -40), (30, 30), (-60, -20), (80, 5), (5, 80)])
def test_fisheye_maps_direction_to_equidistant_radius(pipeline, az_deg, el_deg):
    H = 512
    az, el = math.radians(az_deg), math.radians(el_deg)
    crop = pipeline.crop_forward_hemisphere(direction_pano(H, az, el))
    fisheye = pipeline.equirect_to_angular_fisheye(crop)
    x, y = centroid(fisheye)

    # 등거리 투영: r = θ / 90°, 방향은 시선축 수직면의 (오른쪽, 위)
    dx, dy, dz = math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)
    theta = math.acos(dz)
    norm = max(math.hypot(dx, dy), 1e-8)
    expected = (dx / norm * theta / (math.pi / 2), -dy / norm * theta / (math.pi / 2))
    measured = math.hypot(x - expected[0], y - expected[1]) * 90.0
    assert measured < 1.0, f'각도 오차 {measured:.2f}°'


def test_fisheye_angular_error_below_tenth_degree(pipeline):
    """크롭의 각 픽셀에 자기 (방위, 고도)를 값으로 넣어 fisheye 샘플이 등거리 투영식과 일치하는지 봅니다."""
    H = 512
    c = (torch.arange(H, dtype=torch.float64) + 0.5) / H * 2 - 1
    y, x = torch.meshgrid(c, c, indexing='ij')
    crop = torch.stack([x * 90, y * 90, torch.zeros_like(x)]).unsqueeze(0)
    fisheye = pipeline.equirect_to_angular_fisheye(crop)

    r = torch.sqrt(x ** 2 + y ** 2)
    theta = r * math.pi / 2
    expected = torch.stack([x / r * torch.sin(theta), y / r * torch.sin(theta), torch.cos(theta)])
    az, el = torch.deg2rad(fisheye[0, 0]), torch.deg2rad(fisheye[0, 1])
    sampled = torch.stack([torch.cos(el) * torch.sin(az), torch.sin(el), torch.cos(el) * torch.cos(az)])
    angle = torch.rad2deg(torch.acos((expected * sampled).sum(dim=0).clamp(-1, 1)))
    inside = r < 0.98
    assert angle[inside].mean() < 0.1
    assert torch.quantile(angle[inside], 0.99) < 0.5


def test_fisheye_outside_circle_is_zero_and_center_is_forward(pipeline):
    crop = torch.ones(1, 3, 64, 64)
    fisheye = pipeline.equirect_to_angular_fisheye(crop)
    assert fisheye[0, 0, 0, 0] == 0
    assert fisheye[0, 0, 32, 32] == 1


def test_crop_follows_azimuth(pipeline):
    H = 128
    az = math.radians(100)
    crop = pipeline.crop_forward_hemisphere(direction_pano(H, az, 0), az)
    x, y = centroid(crop)
    assert abs(x) < 0.05 and abs(y) < 0.05


def test_uniform_fisheye_ev_is_pi_l(pipeline):
    """균일 휘도 L의 반구는 Ev = πL (왕복 후에도 유지)."""
    fisheye = pipeline.equirect_to_angular_fisheye(torch.full((1, 3, 256, 256), 100.0))
    ev = PhysicalMetrics().compute_vertical_illuminance(fisheye, projection='fisheye')
    assert ev.item() == pytest.approx(math.pi * 100.0, rel=0.01)


# ---- 추론

def test_estimate_composites_input_and_keeps_absolute_scale():
    G = make_G(res=64)
    pipeline = ValidationPipeline(G, HDRUpscaler(mode='none'), device='cpu')
    nfov = np.random.RandomState(0).uniform(40, 60, size=(48, 64, 3)).astype(np.float32)
    result = pipeline.estimate_from_nfov(nfov, vfov=55.1, inv_steps=2, tune='none', lambda_struct=0)
    panorama, mask, target = result['panorama'], result['mask'], result['masked_pano']
    assert panorama.shape[2:] == (64, 128)
    assert mask.sum() > 0
    assert torch.allclose(panorama * mask, target * mask)
    assert panorama.min() >= 0

    raw = pipeline.estimate_from_nfov(nfov, vfov=55.1, inv_steps=2, tune='none', lambda_struct=0, composite_input=False)
    assert not torch.allclose(raw['panorama'] * mask, target * mask)

    # 입력을 10배 밝히면 s가 그만큼 커진다
    bright = pipeline.estimate_from_nfov(nfov * 10, vfov=55.1, inv_steps=2, tune='none', lambda_struct=0)
    assert float(bright['log_s'] - result['log_s']) == pytest.approx(math.log(10), abs=0.5)


def test_tune_generator_changes_only_adapter_and_copy():
    G = adapted_G()
    before = copy.deepcopy(G.state_dict())
    pipeline = ValidationPipeline(G, HDRUpscaler(mode='none'), device='cpu')
    nfov = np.random.RandomState(0).uniform(40, 60, size=(48, 64, 3)).astype(np.float32)
    pipeline.estimate_from_nfov(nfov, vfov=55.1, inv_steps=2, tune='adapter', tune_steps=2, lambda_struct=0)
    for name, value in G.state_dict().items():
        assert torch.equal(value, before[name]), name

    G2 = copy.deepcopy(G)
    target = torch.rand(1, 3, 64, 128) * 50
    mask = torch.ones(1, 1, 64, 128)
    w = G2.mapping(torch.randn(1, G2.z_dim), None)[:, :1]
    w_projector.tune_generator(G2, w, torch.zeros(1), target, mask, mode='adapter', num_steps=2, lambda_struct=0, device='cpu')
    adapter_ids = {id(p) for p in get_s2r_adapter_parameters(G2)}
    changed = []
    for (name, new), old in zip(G2.named_parameters(), G.parameters()):
        if not torch.equal(new, old):
            changed.append(name)
            assert id(new) in adapter_ids, name
        assert not new.requires_grad
    assert changed


def test_tune_generator_requires_adapter():
    G = make_G(res=64)
    with pytest.raises(ValueError):
        w_projector.tune_generator(G, torch.zeros(1, 1, 32), torch.zeros(1), torch.zeros(1, 3, 64, 128), torch.ones(1, 1, 64, 128), mode='adapter', device='cpu')


def test_adapter_tune_falls_back_without_adapter():
    pipeline = ValidationPipeline(make_G(res=64), HDRUpscaler(mode='none'), device='cpu')
    nfov = np.full((48, 64, 3), 30, dtype=np.float32)
    result = pipeline.estimate_from_nfov(nfov, vfov=55.1, inv_steps=1, tune='adapter', tune_steps=1, lambda_struct=0)
    assert torch.isfinite(result['panorama']).all()


def test_run_writes_fisheye_with_view_and_luminance(tmp_path):
    pipeline = ValidationPipeline(make_G(res=64), HDRUpscaler(mode='bicubic'), device='cpu')
    source = tmp_path / 'nfov.exr'
    ezexr.imwrite(str(source), np.full((48, 64, 3), 30, dtype=np.float32), pixeltype='FLOAT')
    out = tmp_path / 'out.hdr'
    result = pipeline.run(input_path=str(source), vfov=55.1, azimuth=math.radians(30), output_path=str(out), inv_steps=1, tune='none', save_intermediate=True, lambda_struct=0)
    assert result['fisheye'].shape[2:] == (128, 128)
    assert result['sr_check']['preserved']
    assert read_radiance_view(str(out)) == FISHEYE_VIEW
    for key in ('panorama', 'cropped', 'upscaled'):
        assert (tmp_path / f'out_{key}.exr').is_file()

    # evalglare가 읽는 Radiance 휘도가 내부 휘도와 같아야 한다
    stored = read_hdr_cdm2(str(out), match_luminance=False)
    expected = result['fisheye'][0].permute(1, 2, 0).numpy()
    y_rad = 0.265 * stored[..., 0] + 0.670 * stored[..., 1] + 0.065 * stored[..., 2]
    y_709 = 0.2126 * expected[..., 0] + 0.7152 * expected[..., 1] + 0.0722 * expected[..., 2]
    bright = y_709 > 1
    assert bright.any()
    assert np.median(y_rad[bright] / y_709[bright]) == pytest.approx(1.0, abs=0.02)


# ---- TTA

def test_tta_requires_adapter():
    with pytest.raises(ValueError):
        run_tta(make_G(res=64), torch.zeros(1, 3, 64, 128), torch.ones(1, 1, 64, 128), device='cpu')


def test_tta_requires_identity():
    G = adapted_G()
    with pytest.raises(ValueError):
        run_tta(G, torch.zeros(1, 3, 64, 128), torch.ones(1, 1, 64, 128), augmentations=[FlipAug()], device='cpu')


def test_w_radius_reaches_projection():
    G = adapted_G()
    pipeline = ValidationPipeline(G, HDRUpscaler(mode='none'), device='cpu')
    nfov = np.random.RandomState(0).uniform(40, 60, size=(48, 64, 3)).astype(np.float32)
    options = dict(vfov=55.1, inv_steps=5, tune_steps=1, lambda_struct=0, w_radius=0.01)
    for tta in (False, True):
        result = pipeline.estimate_from_nfov(nfov, tta=tta, **options)
        stats = pipeline._w_stats
        assert (result['w'] - stats.w_avg).norm(dim=2).item() <= 0.01 * stats.w_std * (1 + 1e-5)


def test_default_augmentations_exclude_exposure():
    names = [type(aug) for aug in default_tta_augmentations()]
    assert IdentityAug in names and FlipAug in names and PermAug in names and names.count(WBAug) == 2
    assert all(type(aug).__name__ != 'ExpAug' for aug in default_tta_augmentations())


def test_tta_keeps_original_generator_and_modulates_scales():
    G = adapted_G()
    before = copy.deepcopy(G.state_dict())
    torch.manual_seed(1)
    target = torch.rand(1, 3, 64, 128) * 50
    mask = torch.zeros(1, 1, 64, 128)
    mask[..., 16:48, 48:80] = 1
    result = run_tta(G, target, mask, inv_steps=2, tune_steps=2, uncertainty_scale=100.0, lambda_struct=0, device='cpu')
    for name, value in G.state_dict().items():
        assert torch.equal(value, before[name]), name
    assert 0 < result['uncertainty'] <= 0.5
    base = get_adapter_scales(G)[0]
    assert result['scale1'] == pytest.approx(base[1] * (1 - result['uncertainty']), rel=1e-3)
    assert result['scale2'] == pytest.approx(base[2] * (1 + result['uncertainty']), rel=1e-3)
    assert result['panorama'].shape == (1, 3, 64, 128)
    assert torch.isfinite(result['panorama']).all()
    assert get_adapter_scales(G)[0][1] != result['scale1']
    assert result['generator'] is not G


# ---- 얇은 진입점

@pytest.fixture
def coach(tmp_path, monkeypatch):
    from functools import partial
    from PTI_utils import paths_config
    from training.coaches import my_coach
    G = adapted_G()
    snapshot = tmp_path / 'net.pkl'
    write_snapshot(snapshot, G)
    monkeypatch.setattr(paths_config, 'stylegan2_ada_ffhq', str(snapshot))
    monkeypatch.setattr(paths_config, 'checkpoints_dir', str(tmp_path / 'out'))
    monkeypatch.setattr(my_coach, 'run_tta', partial(my_coach.run_tta, inv_steps=1, tune_steps=1, lambda_struct=0))
    source = tmp_path / 'input.exr'
    ezexr.imwrite(str(source), np.full((48, 64, 3), 30, dtype=np.float32), pixeltype='FLOAT')
    instance = my_coach.MyCoach([str(source)], device='cpu')
    instance.pipeline.estimate_from_nfov = partial(instance.pipeline.estimate_from_nfov, inv_steps=1, tune='none', lambda_struct=0)
    return instance, tmp_path / 'out'


def test_coach_train_writes_panorama(coach):
    instance, outdir = coach
    instance.train()
    assert ezexr.imread(str(outdir / 'input_test.exr')).shape[:2] == (64, 128)


def test_coach_tta_returns_uncertainty(coach):
    instance, outdir = coach
    results = instance.train_with_tta(num_augmentations=2)
    assert results[0]['name'] == 'input'
    assert 0 <= results[0]['uncertainty'] <= 0.5
    assert (outdir / 'input_tta.exr').is_file()


def test_test_lighting_refuses_edit_mode(monkeypatch):
    import test_lighting
    from PTI_utils import hyperparameters
    monkeypatch.setattr(hyperparameters, 'edit', True)
    with pytest.raises(NotImplementedError):
        test_lighting.run()


# ---- 평가

def test_aggregate_ignores_nan():
    row = dict(delta_ev_signed=0.0, rmse_transition=float('nan'), rmse_transition_pred=1.0, rmse_background=1.0, rmse_glare=float('nan'), peak_error_rel=0.1, pu21_psnr=30.0, hist_intersection=0.5)
    summary = aggregate([dict(row, delta_ev_rel=5.0), dict(row, delta_ev_rel=15.0), dict(row, delta_ev_rel=float('nan'))])
    assert summary['delta_ev_rel']['count'] == 2
    assert summary['within_10_percent'] == 0.5
    assert summary['rmse_transition']['count'] == 0


def test_evaluate_end_to_end(tmp_path):
    G = make_G(res=64)
    snapshot = tmp_path / 'net.pkl'
    write_snapshot(snapshot, G)

    data = tmp_path / 'laval'
    data.mkdir()
    rng = np.random.RandomState(0)
    names = ['a.exr', 'b.exr']
    for name in names:
        image = rng.uniform(5, 50, size=(64, 128, 3)).astype(np.float32)
        image[56:] = 0  # 바닥 결손
        ezexr.imwrite(str(data / name), image, pixeltype='FLOAT')
    split = tmp_path / 'split.json'
    split.write_text(json.dumps(dict(train=[], val=[], test=names, test_selected=names[:1])))

    outdir = tmp_path / 'out'
    summary = evaluate(str(snapshot), str(data), str(split), 'test', str(outdir), views=2, sr='bicubic', tune='none', inv_steps=1, device='cpu', lambda_struct=0)
    assert summary['num_images'] == 2
    assert summary['all']['delta_ev_rel']['count'] == 4
    assert summary['test_selected']['delta_ev_rel']['count'] == 2
    assert '보장' in summary['limitations']

    with open(outdir / 'metrics.csv', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert {row['name'] for row in rows} == {'a_v0', 'a_v1', 'b_v0', 'b_v1'}
    for row in rows:
        assert float(row['ev_gt']) > 0 and float(row['ev_pred']) > 0
        for sub in ('pred', 'gt'):
            path = outdir / sub / f"{row['name']}.hdr"
            assert read_radiance_view(str(path)) == FISHEYE_VIEW
            assert read_hdr_cdm2(str(path)).shape == (128, 128, 3)
    assert 'evalglare -vta -vv 180 -vh 180 pred/a_v0.hdr' in (outdir / 'run_evalglare.sh').read_text()

    dgp_csv = tmp_path / 'dgp.csv'
    dgp_csv.write_text('name,dgp_pred,dgp_gt\na_v0,0.30,0.31\na_v1,0.50,0.30\n')
    result = summarize_dgp(str(outdir), str(dgp_csv))
    assert result['num_valid'] == 2


def test_evaluate_resumes_from_partial_csv(tmp_path):
    snapshot = tmp_path / 'net.pkl'
    write_snapshot(snapshot, make_G(res=64))
    data = tmp_path / 'laval'
    data.mkdir()
    for name in ('a.exr', 'b.exr'):
        ezexr.imwrite(str(data / name), np.random.RandomState(0).uniform(5, 50, size=(64, 128, 3)).astype(np.float32), pixeltype='FLOAT')
    split = tmp_path / 'split.json'
    split.write_text(json.dumps(dict(test=['a.exr', 'b.exr'])))
    outdir = tmp_path / 'out'
    options = dict(views=2, sr='none', tune='none', inv_steps=1, device='cpu', lambda_struct=0)
    evaluate(str(snapshot), str(data), str(split), 'test', str(outdir), limit=1, **options)

    # 쓰다 끊긴 행을 흉내 내고, 이미 계산한 행이 다시 계산되지 않는지 봅니다.
    lines = (outdir / 'metrics.csv').read_text().splitlines()
    assert len(lines) == 3
    (outdir / 'metrics.csv').write_text('\n'.join(lines[:2]) + '\n' + lines[2][:10])
    first = lines[1].split(',')
    assert first[0] == 'a_v0'
    summary = evaluate(str(snapshot), str(data), str(split), 'test', str(outdir), **options)
    assert summary['all']['delta_ev_rel']['count'] == 4
    with open(outdir / 'metrics.csv', newline='') as f:
        rows = list(csv.DictReader(f))
    assert [row['name'] for row in rows] == ['a_v0', 'a_v1', 'b_v0', 'b_v1']
    assert rows[0]['log_s'] == first[-1]


def test_evaluate_is_reproducible_regardless_of_order(tmp_path):
    snapshot = tmp_path / 'net.pkl'
    write_snapshot(snapshot, make_G(res=64))
    data = tmp_path / 'laval'
    data.mkdir()
    for i, name in enumerate(('a.exr', 'b.exr')):
        ezexr.imwrite(str(data / name), np.random.RandomState(i).uniform(5, 50, size=(64, 128, 3)).astype(np.float32), pixeltype='FLOAT')

    def run(outdir, names, seed=0):
        split = tmp_path / f'{outdir}.json'
        split.write_text(json.dumps(dict(test=names)))
        evaluate(str(snapshot), str(data), str(split), 'test', str(tmp_path / outdir), views=1, sr='none', tune='none', inv_steps=3, device='cpu', lambda_struct=0, seed=seed)
        with open(tmp_path / outdir / 'metrics.csv', newline='') as f:
            return {row['name']: row['log_s'] for row in csv.DictReader(f)}

    first = run('first', ['a.exr', 'b.exr'])
    assert run('reversed', ['b.exr', 'a.exr']) == first
    assert run('other_seed', ['a.exr', 'b.exr'], seed=1) != first
    assert torch.backends.cudnn.deterministic


def test_evaluate_empty_subset_is_an_error(tmp_path):
    snapshot = tmp_path / 'net.pkl'
    write_snapshot(snapshot, make_G(res=64))
    split = tmp_path / 'split.json'
    split.write_text(json.dumps(dict(test=[])))
    with pytest.raises(ValueError):
        evaluate(str(snapshot), str(tmp_path), str(split), 'test', str(tmp_path / 'out'), sr='none', device='cpu')


def test_evaluate_scale_does_not_see_outside_of_input(tmp_path):
    """s는 NFoV만으로 정해지므로 입력 밖 정답을 바꿔도 달라지지 않습니다."""
    snapshot = tmp_path / 'net.pkl'
    write_snapshot(snapshot, make_G(res=64))
    image = np.random.RandomState(0).uniform(5, 50, size=(64, 128, 3)).astype(np.float32)
    log_s = []
    for variant, gain in (('a', 1), ('b', 100)):
        data = tmp_path / variant
        data.mkdir()
        changed = image.copy()
        changed[:, :20] *= gain  # 시선 반대쪽만 변경
        ezexr.imwrite(str(data / 'x.exr'), changed, pixeltype='FLOAT')
        split = tmp_path / f'{variant}.json'
        split.write_text(json.dumps(dict(test=['x.exr'])))
        torch.manual_seed(0)
        evaluate(str(snapshot), str(data), str(split), 'test', str(tmp_path / f'out_{variant}'), views=1, sr='none', tune='none', inv_steps=1, device='cpu', lambda_struct=0)
        with open(tmp_path / f'out_{variant}' / 'metrics.csv', newline='') as f:
            log_s.append(float(next(csv.DictReader(f))['log_s']))
    assert log_s[0] == log_s[1]


def test_tune_generator_keeps_outside_of_input():
    """입력만 크게 다른 정답으로 튜닝해도 입력 밖 출력은 튜닝 전에 묶여 있어야 합니다."""
    G = adapted_G()
    torch.manual_seed(0)
    w = G.mapping(torch.randn(1, G.z_dim), None)[:, :1]
    with torch.no_grad():
        before = G.synthesis(w.repeat([1, G.num_ws, 1]), noise_mode='const')
    mask = torch.zeros(1, 1, 64, 128)
    mask[:, :, 24:40, 50:78] = 1
    target = before * 20
    tuned = w_projector.tune_generator(copy.deepcopy(G), w, torch.zeros(1), target, mask, mode='adapter', num_steps=30, lambda_struct=0, device='cpu')
    with torch.no_grad():
        after = tuned.synthesis(w.repeat([1, G.num_ws, 1]), noise_mode='const')
    change = (after - before).abs() / before.abs().clamp(min=1e-3)
    inside, outside = change[mask.expand_as(change) > 0.5].mean(), change[mask.expand_as(change) <= 0.5].mean()
    assert not torch.equal(after, before)
    assert outside < inside


def test_tune_generator_uses_given_teacher():
    G = adapted_G()
    torch.manual_seed(0)
    w = G.mapping(torch.randn(1, G.z_dim), None)[:, :1]
    with torch.no_grad():
        before = G.synthesis(w.repeat([1, G.num_ws, 1]), noise_mode='const')
    mask = torch.zeros(1, 1, 64, 128)
    options = dict(mode='adapter', num_steps=20, lambda_struct=0, device='cpu')
    unchanged = w_projector.tune_generator(copy.deepcopy(G), w, torch.zeros(1), before, mask, teacher=before, **options)
    moved = w_projector.tune_generator(copy.deepcopy(G), w, torch.zeros(1), before, mask, teacher=before * 3, **options)
    with torch.no_grad():
        a = unchanged.synthesis(w.repeat([1, G.num_ws, 1]), noise_mode='const')
        b = moved.synthesis(w.repeat([1, G.num_ws, 1]), noise_mode='const')
    assert b.mean() > a.mean()
