import copy

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from conftest import make_G
from training.projectors import w_projector as wp

DEVICE = torch.device('cpu')


def target_from(G, seed, gain=1.0):
    torch.manual_seed(seed)
    w = G.mapping(torch.randn(1, 32), None)[:, :1].detach()
    return G.synthesis(w.repeat([1, G.num_ws, 1]), noise_mode='const').detach() * gain, w


def test_recovers_target_better_than_start():
    G = make_G(res=32).eval().requires_grad_(False)
    target, _ = target_from(G, 1)
    mask = torch.ones(1, 1, 32, 64)
    stats = wp.compute_w_stats(G, DEVICE, num_samples=200)
    start = wp.project(G, target, mask, num_steps=1, w_stats=stats, lambda_struct=0, device=DEVICE)
    result = wp.project(G, target, mask, num_steps=120, w_stats=stats, lambda_struct=0, device=DEVICE)
    assert result.phys.item() < 0.7 * start.phys.item()
    assert result.w.shape == (1, 1, 32)


def test_w_stays_within_radius():
    G = make_G(res=32).eval().requires_grad_(False)
    target = torch.full((2, 3, 32, 64), 5000.0)  # G가 표현할 수 없는 입력
    target[:, :, :, ::2] = 0.1
    mask = torch.ones(2, 1, 32, 64)
    stats = wp.compute_w_stats(G, DEVICE, num_samples=200)
    options = dict(num_steps=30, w_stats=stats, lambda_struct=0, device=DEVICE)
    free = wp.project(G, target, mask, w_radius=None, **options)
    limited = wp.project(G, target, mask, w_radius=0.1, **options)
    distance = lambda result: (result.w - stats.w_avg).norm(dim=2) / stats.w_std
    assert (distance(free) > 0.1).all()
    assert (distance(limited) <= 0.1 + 1e-5).all()


def test_exposure_recovers_known_gain():
    G = make_G(res=32).eval().requires_grad_(False)
    target, w = target_from(G, 2, gain=7.0)
    pred = G.synthesis(w.repeat([1, G.num_ws, 1]), noise_mode='const')
    log_s = wp.estimate_log_s(pred, target, torch.ones(1, 1, 32, 64))
    assert abs(np.exp(log_s.item()) - 7.0) < 0.3


def test_zero_pixels_do_not_change_exposure_or_struct_normalization(monkeypatch):
    """사진 안쪽의 0(잘린 그림자)은 손실에는 들어가지만, 로그 평균으로 맞추는 두 노출에서는 빠져야 합니다."""
    G = make_G(res=64).eval().requires_grad_(False)
    stats = wp.compute_w_stats(G, 'cpu')
    with torch.no_grad():
        target = G.synthesis(stats.w_avg.repeat([1, G.num_ws, 1]), noise_mode='const') * 3
    mask = torch.zeros(1, 1, 64, 128)
    mask[:, :, 16:48, 32:96] = 1
    shadow = target.clone()
    shadow[:, :, 20:28, 40:60] = 0
    areas = []
    monkeypatch.setattr(wp, 'load_vgg16', lambda device: None)
    clean = wp.project(G, target, mask, num_steps=0, w_stats=stats, lambda_struct=0, device='cpu')
    monkeypatch.setattr(wp, 'load_vgg16', lambda device: 'vgg')
    monkeypatch.setattr(wp, '_vgg_features', lambda vgg16, hdr, area, **kwargs: areas.append(area) or torch.zeros(1, 4))
    dark = wp.project(G, shadow, mask, num_steps=0, w_stats=stats, struct_crop=True, device='cpu')
    assert clean.log_s.item() == pytest.approx(np.log(3), abs=1e-3)
    assert dark.log_s.item() == pytest.approx(np.log(3), abs=1e-3)
    assert dark.phys.item() > clean.phys.item() + 0.01
    assert len(areas) == 2 and all(area.sum() == mask.sum() - 8 * 20 for area in areas)


def test_batch_images_are_independent():
    G = make_G(res=32).eval().requires_grad_(False)
    t1, _ = target_from(G, 3)
    t2, _ = target_from(G, 4)
    stats = wp.compute_w_stats(G, DEVICE, num_samples=200)
    mask = torch.ones(1, 1, 32, 64)
    torch.manual_seed(5)
    # 스텝이 많으면 반올림 오차가 Adam을 거치며 커져 실행 환경에 따라 기준을 넘습니다.
    w_noise_free = dict(num_steps=10, w_stats=stats, lambda_struct=0, noise_factor=0.0, device=DEVICE)
    single = wp.project(G, t1, mask, **w_noise_free)
    both = wp.project(G, torch.cat([t1, t2]), mask.repeat(2, 1, 1, 1), **w_noise_free)
    assert torch.allclose(single.w[0], both.w[0], atol=1e-4)
    assert torch.allclose(single.phys[0], both.phys[0], rtol=1e-3)


def test_values_outside_mask_do_not_matter():
    G = make_G(res=32).eval().requires_grad_(False)
    target, _ = target_from(G, 6)
    mask = torch.zeros(1, 1, 32, 64)
    mask[:, :, 8:24, 20:44] = 1
    other = target.clone()
    other[:, :, :, :10] = 1e4
    stats = wp.compute_w_stats(G, DEVICE, num_samples=200)
    a = wp.project(G, target, mask, num_steps=10, w_stats=stats, lambda_struct=0, noise_factor=0.0, device=DEVICE)
    b = wp.project(G, other, mask, num_steps=10, w_stats=stats, lambda_struct=0, noise_factor=0.0, device=DEVICE)
    assert torch.allclose(a.w, b.w, atol=1e-5) and torch.allclose(a.log_s, b.log_s, atol=1e-5)


def test_exposure_can_be_disabled_and_generator_is_untouched():
    G = make_G(res=32).train()
    before = copy.deepcopy(G.state_dict())
    target, _ = target_from(G, 7)
    result = wp.project(G, target * 5, torch.ones(1, 1, 32, 64), num_steps=2, w_stats=wp.compute_w_stats(G, DEVICE, num_samples=50), lambda_struct=0, exposure_align=False, device=DEVICE)
    assert result.log_s.item() == 0
    assert G.training
    assert all(p.grad is None for p in G.parameters())
    for key, value in G.state_dict().items():
        if 'w_avg' not in key:
            assert torch.equal(value, before[key]), key


def test_returned_w_reproduces_final_loss():
    G = make_G(res=32).eval().requires_grad_(False)
    target, _ = target_from(G, 8)
    mask = torch.ones(1, 1, 32, 64)
    result = wp.project(G, target, mask, num_steps=10, w_stats=wp.compute_w_stats(G, DEVICE, num_samples=50), lambda_struct=0, device=DEVICE)
    from training.loss import PhysicalLoss
    pred = G.synthesis(result.w.repeat([1, G.num_ws, 1]), noise_mode='const') * torch.exp(result.log_s).view(-1, 1, 1, 1)
    assert abs(PhysicalLoss()(pred, target, mask).item() - result.phys.item()) < 1e-5


def fake_vgg(seen):
    """VGG 대신 입력을 기록하고 그대로 특징으로 돌려줍니다."""
    def forward(image, resize_images, return_lpips):
        seen.append(image.detach().clone())
        return image.flatten(1) / 255
    return forward


def photo_mask(left, width=20, height=64):
    columns = (torch.arange(width) + left) % (2 * height)
    mask = torch.zeros(1, 1, height, 2 * height)
    mask[:, :, 22:42, columns] = 1
    return mask


@pytest.mark.parametrize('left', [0, 50, 108, 118])  # 118은 좌우 끝을 넘어 이어집니다
def test_mask_window_follows_wraparound(left):
    assert wp.mask_window(photo_mask(left)[0, 0] > 0) == (22, 42, left, 20)


def test_mask_window_of_full_and_empty_mask_is_whole_image():
    assert wp.mask_window(torch.ones(8, 16) > 0) == (0, 8, 0, 16)
    assert wp.mask_window(torch.zeros(8, 16) > 0) == (0, 8, 0, 16)


@pytest.mark.parametrize('shape', [(168, 212), (128, 256), (512, 1024), (40, 40), (33, 61)])
def test_resize_area_matches_interpolate(shape):
    image = torch.rand(2, 3, *shape)
    assert torch.allclose(wp._resize_area(image, (128, 256)), F.interpolate(image, size=(128, 256), mode='area'), atol=1e-6)


def test_struct_crop_fills_vgg_input_with_photo(monkeypatch):
    """NFoV 입력은 VGG에 사진 영역만 들어가고, 기본값(Stage 2 짝 계산)은 파노라마 전체가 들어갑니다."""
    G = make_G(res=64).eval().requires_grad_(False)
    stats = wp.compute_w_stats(G, DEVICE, num_samples=50)
    seen = []
    monkeypatch.setattr(wp, 'load_vgg16', lambda device: fake_vgg(seen))
    crops = []
    for left in (50, 118):
        mask = photo_mask(left)
        target = torch.zeros(1, 3, 64, 128)
        pattern = torch.rand(1, 3, 20, 20, generator=torch.Generator().manual_seed(0)) * 100 + 1
        target[:, :, 22:42, (torch.arange(20) + left) % 128] = pattern
        options = dict(num_steps=1, w_stats=stats, noise_factor=0.0, device=DEVICE)
        seen.clear()
        wp.project(G, target, mask, struct_crop=True, **options)
        assert seen[0].shape == (1, 3, 128, 256)
        crops.append(seen[0])
        seen.clear()
        wp.project(G, target, mask, **options)
        assert not torch.allclose(seen[0], crops[-1])
    # 첫 특징은 정답 쪽입니다. 사진이 ERP의 어디에 있든 같은 그림이어야 합니다.
    assert torch.allclose(crops[0], crops[1], atol=1e-3)
    expected = wp._resize_area(wp.tonemap_ldr(pattern) * 255, (128, 256))
    assert torch.allclose(crops[0], expected, atol=1e-2)


def test_struct_crop_batch_matches_single(monkeypatch):
    G = make_G(res=64).eval().requires_grad_(False)
    stats = wp.compute_w_stats(G, DEVICE, num_samples=50)
    monkeypatch.setattr(wp, 'load_vgg16', lambda device: fake_vgg([]))
    target = torch.rand(2, 3, 64, 128) * 50
    mask = torch.cat([photo_mask(50), photo_mask(118)])
    options = dict(num_steps=3, w_stats=stats, struct_crop=True, noise_factor=0.0, device=DEVICE)
    both = wp.project(G, target, mask, **options)
    single = wp.project(G, target[1:], mask[1:], **options)
    assert torch.allclose(both.struct[1], single.struct[0], rtol=1e-3)
    assert torch.allclose(both.w[1], single.w[0], atol=1e-4)


def test_pivotal_tuning_fits_photo_and_stops_at_threshold(monkeypatch):
    """원래 PTI: 사진 영역에 맞춰 G 전체를 고치고, LPIPS가 기준 이하면 멈춥니다."""
    G = make_G(res=64).eval().requires_grad_(False)
    _, w = target_from(G, 1)
    target, mask = torch.full((1, 3, 64, 128), 30.0), photo_mask(118)
    log_s = torch.zeros(1)
    distance = torch.tensor(1.0)
    monkeypatch.setattr(wp, 'load_lpips', lambda device: lambda a, b: (a - b).abs().mean() * 0 + distance)
    from training.loss import PhysicalLoss
    phys = lambda net: PhysicalLoss()(net.synthesis(w.repeat([1, G.num_ws, 1]), noise_mode='const'), target, mask).item()

    tuned, steps = wp.pivotal_tuning(copy.deepcopy(G), w, log_s, target, mask, num_steps=30, device=DEVICE)
    assert steps == 30 and phys(tuned) < phys(G)
    assert all(not p.requires_grad and p.grad is None for p in tuned.parameters())
    changed = [name for name, p in tuned.synthesis.named_parameters() if not torch.equal(p, dict(G.synthesis.named_parameters())[name])]
    assert len(changed) > 0.9 * len(list(G.synthesis.parameters()))
    assert all(torch.equal(p, q) for p, q in zip(tuned.mapping.parameters(), G.mapping.parameters()))

    distance.fill_(0.05)
    untouched, steps = wp.pivotal_tuning(copy.deepcopy(G), w, log_s, target, mask, num_steps=30, device=DEVICE)
    assert steps == 0 and all(torch.equal(p, q) for p, q in zip(untouched.parameters(), G.parameters()))
