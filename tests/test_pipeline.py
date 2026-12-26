import copy
import csv
import json
import math
import pickle

import numpy as np
import pytest
import torch

from conftest import make_D, make_G
import evaluate_physical
from evaluate_physical import aggregate, evaluate, summarize_dgp
from inference.super_resolution import HDRUpscaler
from inference.tta import default_tta_augmentations, run_tta
from inference.validation_pipeline import FISHEYE_VIEW, ValidationPipeline
from metrics.physical_metrics import PhysicalMetrics
from skylibs import ezexr
from training.projectors import w_projector
from training.s2r_adapter import apply_s2r_adapter_to_generator, get_adapter_scales, get_s2r_adapter_parameters
from training.tta_augment import FlipAug, IdentityAug, PermAug, WBAug
from utils.hdr_utils import nfov_to_erp, read_hdr_cdm2, read_radiance_view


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
    panorama, mask = result['panorama'], result['mask']
    measured, _ = nfov_to_erp(nfov, vfov=55.1, erp_h=64, linear=True)
    target = torch.from_numpy(measured.transpose(2, 0, 1)[None].copy())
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


@pytest.mark.parametrize('shape,expected', [((48, 64), 58.9), ((64, 48), 73.9)])
def test_run_computes_vfov_from_photo_aspect(tmp_path, monkeypatch, shape, expected):
    pipeline = ValidationPipeline(make_G(res=64), HDRUpscaler(mode='none'), device='cpu')
    source = tmp_path / 'nfov.exr'
    ezexr.imwrite(str(source), np.full((*shape, 3), 30, dtype=np.float32), pixeltype='FLOAT')
    used = []
    original = pipeline.estimate_from_nfov

    def spy(image, vfov, *args, **kwargs):
        used.append(vfov)
        return original(image, vfov, *args, **kwargs)

    monkeypatch.setattr(pipeline, 'estimate_from_nfov', spy)
    options = dict(input_path=str(source), output_path=str(tmp_path / 'out.hdr'), inv_steps=1, lambda_struct=0)
    pipeline.run(**options)
    pipeline.run(vfov=40.0, **options)
    assert used == [pytest.approx(expected, abs=0.05), 40.0]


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


def test_composite_uses_linear_mean_and_keeps_model_output():
    pipeline = ValidationPipeline(adapted_G(), HDRUpscaler(mode='none'), device='cpu')
    photo = np.full((384, 512, 3), 20.0, dtype=np.float32)
    photo[::4, ::4] = 5000.0  # 로그 평균으로 줄이면 크게 어두워지는 무늬
    options = dict(vfov=58.9, inv_steps=1, lambda_struct=0)
    torch.manual_seed(0)
    result = pipeline.estimate_from_nfov(photo, **options)
    inside = result['mask'].expand_as(result['panorama']) > 0
    assert torch.equal(result['panorama'][~inside], result['panorama_model'][~inside])
    assert result['panorama'][inside].mean().item() == pytest.approx(photo.mean(), rel=0.1)
    assert result['masked_pano'][inside].mean().item() < 0.3 * photo.mean()  # 역전환은 로그 평균을 씁니다
    torch.manual_seed(0)
    raw = pipeline.estimate_from_nfov(photo, composite_input=False, **options)
    assert torch.equal(raw['panorama'], result['panorama_model'])


@pytest.mark.parametrize('tune', ['none', 'pti'])
def test_black_border_is_filled_by_model_and_keeps_scale(monkeypatch, tune):
    """검은 테두리는 배율, PTI, 덮어쓰기에서 빠지고 안쪽 그림자는 사진 값으로 덮입니다."""
    masks = []
    monkeypatch.setattr(w_projector, 'pivotal_tuning', lambda G, w, log_s, target, mask, **kwargs: masks.append(mask) or (G, 0))
    pipeline = ValidationPipeline(adapted_G(), HDRUpscaler(mode='none'), device='cpu')
    photo = np.full((384, 512, 3), 20.0, dtype=np.float32)
    options = dict(vfov=58.9, inv_steps=1, lambda_struct=0, tune=tune)
    torch.manual_seed(0)
    clean = pipeline.estimate_from_nfov(photo, **options)
    photo[:30] = photo[-30:] = photo[:, :30] = photo[:, -30:] = 0
    photo[150:240, 200:320] = 0
    torch.manual_seed(0)
    result = pipeline.estimate_from_nfov(photo, **options)
    assert result['log_s'].item() == pytest.approx(clean['log_s'].item(), abs=0.05)
    removed = ((clean['mask'] > 0) & (result['mask'] == 0)).expand_as(result['panorama'])
    assert removed.any() and torch.equal(result['panorama'][removed], result['panorama_model'][removed])
    assert result['panorama_model'][removed].min() > 0
    assert (result['panorama'][:, :, 32, 64] == 0).all() and result['mask'][0, 0, 32, 64] == 1
    if tune == 'pti':
        assert torch.equal(masks[-1], result['mask'])


def test_photo_without_any_light_is_an_error(pipeline):
    with pytest.raises(ValueError, match='값이 있는 픽셀'):
        pipeline.estimate_from_nfov(np.zeros((48, 64, 3), dtype=np.float32), vfov=58.9, inv_steps=1)


def test_pti_option_reaches_pivotal_tuning(monkeypatch):
    calls = []
    monkeypatch.setattr(w_projector, 'pivotal_tuning', lambda G, *args, **kwargs: calls.append(kwargs['num_steps']) or (G, 3))
    pipeline = ValidationPipeline(adapted_G(), HDRUpscaler(mode='none'), device='cpu')
    nfov = np.random.RandomState(0).uniform(40, 60, size=(48, 64, 3)).astype(np.float32)
    result = pipeline.estimate_from_nfov(nfov, vfov=58.9, inv_steps=1, tune='pti', lambda_struct=0)
    pipeline.estimate_from_nfov(nfov, vfov=58.9, inv_steps=1, tune='pti', tune_steps=7, lambda_struct=0)
    assert calls == [350, 7] and result['pti_steps'] == 3


def test_photo_input_uses_cropped_struct_loss(monkeypatch):
    """추론과 TTA는 구조 손실을 사진 영역만 잘라 계산해야 합니다."""
    calls = []
    original = w_projector.project
    monkeypatch.setattr(w_projector, 'project', lambda *args, **kwargs: calls.append(kwargs.get('struct_crop', False)) or original(*args, **kwargs))
    pipeline = ValidationPipeline(adapted_G(), HDRUpscaler(mode='none'), device='cpu')
    nfov = np.random.RandomState(0).uniform(40, 60, size=(48, 64, 3)).astype(np.float32)
    for tta in (False, True):
        pipeline.estimate_from_nfov(nfov, vfov=58.9, inv_steps=1, tune_steps=1, tta=tta, lambda_struct=0)
    assert len(calls) == 1 + len(default_tta_augmentations()) and all(calls)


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
    assert summary['all_model']['delta_ev_rel']['count'] == 4
    # 입력 영역이 정답으로 덮이므로 두 지표가 같으면 덮어쓰기 전 값을 따로 내지 않은 것입니다.
    assert summary['all_model']['delta_ev_rel']['median'] != summary['all']['delta_ev_rel']['median']
    assert '보장' in summary['limitations']

    with open(outdir / 'metrics.csv', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert {row['name'] for row in rows} == {'a_v0', 'a_v1', 'b_v0', 'b_v1'}
    for row in rows:
        assert float(row['ev_gt']) > 0 and float(row['ev_pred']) > 0
        for sub in ('pred', 'pred_model', 'gt'):
            path = outdir / sub / f"{row['name']}.hdr"
            assert read_radiance_view(str(path)) == FISHEYE_VIEW
            assert read_hdr_cdm2(str(path)).shape == (128, 128, 3)
    assert 'evalglare -vta -vv 180 -vh 180 pred/a_v0.hdr' in (outdir / 'run_evalglare.sh').read_text()

    dgp_csv = tmp_path / 'dgp.csv'
    dgp_csv.write_text('name,dgp_pred,dgp_gt\na_v0,0.30,0.31\na_v1,0.50,0.30\n')
    result = summarize_dgp(str(outdir), str(dgp_csv))
    assert result['num_valid'] == 2 and 'model' not in result
    assert result['dgp_diff']['abs_median'] == pytest.approx(0.105) and result['dgp_diff']['signed_median'] == pytest.approx(0.095)
    assert result['accuracy'] == 50 and result['majority_accuracy'] == 100
    assert result['bright']['num_valid'] == 0 and result['bright']['dgp_diff'] is None  # 380 lx 이상이 없는 데이터


def _write_metrics(path, ev):
    fields = evaluate_physical.METRIC_FIELDS
    with open(path, 'wt', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows([dict(dict.fromkeys(fields, 0.0), name=name, image=name, view=0, selected=False, ev_gt=value) for name, value in ev.items()])


def test_dgp_summary_splits_bright_views_and_model_output(tmp_path):
    _write_metrics(tmp_path / 'metrics.csv', dict(dark=50.0, edge=380.0, bright=2000.0))
    dgp_csv = tmp_path / 'dgp.csv'
    dgp_csv.write_text('name,dgp_pred,dgp_gt,dgp_pred_model\ndark,0.10,0.10,0.20\nedge,0.30,0.20,0.40\nbright,0.50,0.20,0.60\n')
    result = summarize_dgp(str(tmp_path), str(dgp_csv))
    assert result['dgp_diff']['abs_median'] == pytest.approx(0.1)
    assert result['bright']['num_valid'] == 2 and result['bright']['dgp_diff']['abs_median'] == pytest.approx(0.2)
    assert result['model']['dgp_diff']['abs_median'] == pytest.approx(0.2)
    assert json.loads((tmp_path / 'dgp_summary.json').read_text())['bright_min_ev'] == 380

    dgp_csv.write_text('name,dgp_pred,dgp_gt\nunknown,0.1,0.1\n')
    with pytest.raises(ValueError, match='metrics.csv'):
        summarize_dgp(str(tmp_path), str(dgp_csv))


def test_metrics_csv_of_other_version_is_rejected(tmp_path):
    (tmp_path / 'metrics.csv').write_text('name,image\na_v0,a.exr\n')
    with pytest.raises(ValueError, match='outdir'):
        evaluate_physical.read_metric_rows(str(tmp_path / 'metrics.csv'))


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
    assert [rows[0][key] for key in evaluate_physical.METRIC_FIELDS] == first


def test_evaluate_refuses_to_mix_settings_in_one_folder(tmp_path):
    """같은 폴더에서 체크포인트나 설정을 바꾸면 이전 수치가 새 결과로 나오지 않고 멈춰야 합니다."""
    torch.manual_seed(0)
    write_snapshot(tmp_path / 'a.pkl', make_G(res=64))
    write_snapshot(tmp_path / 'b.pkl', make_G(res=64))
    ezexr.imwrite(str(tmp_path / 'x.exr'), np.random.RandomState(0).uniform(5, 50, size=(64, 128, 3)).astype(np.float32), pixeltype='FLOAT')
    split = tmp_path / 'split.json'
    split.write_text(json.dumps(dict(test=['x.exr'], val=['x.exr'])))

    def run(checkpoint='a.pkl', subset='test', **changes):
        options = dict(dict(views=1, sr='none', inv_steps=1, device='cpu', lambda_struct=0), **changes)
        return evaluate(str(tmp_path / checkpoint), str(tmp_path), str(split), subset, str(tmp_path / 'out'), **options)

    before = run()
    for changes, name in ((dict(checkpoint='b.pkl'), 'checkpoint_sha1'), (dict(subset='val'), 'subset'), (dict(views=2), 'views'),
                          (dict(tune='pti'), 'tune'), (dict(w_radius=2.0), 'w_radius'), (dict(seed=1), 'seed'), (dict(inv_steps=2), 'inv_steps')):
        with pytest.raises(ValueError, match=f'{name} .*outdir'):
            run(**changes)
    assert run() == before
    (tmp_path / 'out' / 'settings.json').unlink()
    with pytest.raises(ValueError, match='settings.json'):
        run()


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
    assert torch.backends.cudnn.allow_tf32 and torch.backends.cuda.matmul.allow_tf32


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
