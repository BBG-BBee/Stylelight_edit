import copy

import numpy as np
import torch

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


def test_batch_images_are_independent():
    G = make_G(res=32).eval().requires_grad_(False)
    t1, _ = target_from(G, 3)
    t2, _ = target_from(G, 4)
    stats = wp.compute_w_stats(G, DEVICE, num_samples=200)
    mask = torch.ones(1, 1, 32, 64)
    torch.manual_seed(5)
    w_noise_free = dict(num_steps=20, w_stats=stats, lambda_struct=0, noise_factor=0.0, device=DEVICE)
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
