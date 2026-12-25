import numpy as np
import pytest
import torch

from conftest import make_D, make_G
from training.loss import PhysicalLoss, ConsistencyLoss, StyleGAN2Loss
from training.tonemapping import hdr_to_log_domain, exposure_normalize, tonemap_ldr, hdr_to_uint8


def _loss(batch=4):
    G, D = make_G().train(), make_D().train()
    return G, D, StyleGAN2Loss(device=torch.device('cpu'), G_mapping=G.mapping, G_synthesis=G.synthesis, D=D, r1_gamma=1.0, pl_weight=2.0)


@pytest.mark.parametrize('phase,target', [('Gmain', 'G'), ('Greg', 'G'), ('Dmain', 'D'), ('Dreg', 'D')])
def test_phase_step_has_finite_grads(phase, target):
    G, D, loss = _loss()
    module = G if target == 'G' else D
    module.requires_grad_(True)
    real = torch.rand(4, 3, 64, 128) * 100
    loss.accumulate_gradients(phase, real, torch.zeros(4, 0), torch.randn(4, 32), torch.zeros(4, 0), sync=True, gain=1)
    grads = [p.grad for p in module.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_pl_with_batch_one():
    G, D, loss = _loss()
    G.requires_grad_(True)
    loss.accumulate_gradients('Greg', torch.rand(1, 3, 64, 128), torch.zeros(1, 0), torch.randn(1, 32), torch.zeros(1, 0), sync=True, gain=1)
    assert torch.isfinite(loss.pl_mean)


def test_d_gradient_reaches_g_at_high_luminance():
    G, D, loss = _loss()
    G.requires_grad_(True)
    G.synthesis.output_scale = 1000.0
    loss.accumulate_gradients('Gmain', torch.rand(2, 3, 64, 128), torch.zeros(2, 0), torch.randn(2, 32), torch.zeros(2, 0), sync=True, gain=1)
    total = sum(p.grad.abs().sum().item() for p in G.synthesis.parameters() if p.grad is not None)
    assert total > 0


def test_log_domain_values():
    x = torch.tensor([0.0, 1e4, 1e5])
    y = hdr_to_log_domain(x)
    assert abs(y[0] + 1) < 1e-6 and abs(y[1] - 1) < 1e-5 and abs(y[2] - 1.5) < 0.01


def test_tonemap_is_scale_invariant_and_bounded():
    x = torch.rand(2, 3, 8, 16) * 100
    assert torch.allclose(exposure_normalize(x * 1000, eps=1e-6), exposure_normalize(x, eps=1e-6), rtol=1e-4)
    t = tonemap_ldr(x)
    assert t.min() >= 0 and t.max() <= 1
    u = hdr_to_uint8(x)
    assert u.dtype == torch.uint8


def test_physical_loss_zero_when_equal_and_ignores_invalid():
    loss = PhysicalLoss()
    gt = torch.rand(2, 3, 16, 32) * 2000
    assert loss(gt, gt).item() == 0
    valid = torch.ones(2, 1, 16, 32)
    valid[:, :, 12:] = 0
    pred = gt.clone()
    pred[:, :, 12:] = 1e4  # 결손 영역의 오차는 무시된다.
    assert loss(pred, gt, valid).item() == 0
    assert loss(pred, gt).item() > 0


def test_physical_loss_weights_transition_and_per_image():
    loss = PhysicalLoss()
    bg = torch.full((1, 3, 16, 32), 100.0)
    glare = torch.full((1, 3, 16, 32), 2000.0)
    bg_err = loss(bg * 1.1, bg).item()
    glare_err = loss(glare * 1.1, glare).item()
    assert glare_err > 5 * bg_err
    both = loss(torch.cat([bg * 1.1, glare * 1.1]), torch.cat([bg, glare]), per_image=True)
    assert both.shape == (2,)
    assert abs(both[0].item() - bg_err) < 1e-5 and abs(both[1].item() - glare_err) < 1e-5


def test_physical_loss_sin_theta_weight():
    loss = PhysicalLoss()
    gt = torch.full((1, 3, 64, 128), 100.0)
    pole = gt.clone()
    pole[:, :, :2] = 110.0
    equator = gt.clone()
    equator[:, :, 31:33] = 110.0
    assert loss(equator, gt).item() > 5 * loss(pole, gt).item()


def test_physical_loss_gradient_finite_near_zero():
    pred = torch.zeros(1, 3, 8, 16, requires_grad=True)
    PhysicalLoss()(pred + 1e-9, torch.full((1, 3, 8, 16), 50.0)).backward()
    assert torch.isfinite(pred.grad).all()


@pytest.mark.slow
def test_consistency_is_scale_invariant():
    pytest.importorskip('lpips')
    try:
        c = ConsistencyLoss(size=(64, 128))
    except Exception as err:
        pytest.skip(f'LPIPS 가중치를 불러올 수 없습니다: {err}')
    x = torch.rand(1, 3, 64, 128) * 50 + 1
    y = torch.rand(1, 3, 64, 128) * 50 + 1
    same_scale = c(x, x * 100).item()
    different = c(x, y).item()
    assert same_scale < 0.02 and different > 10 * same_scale


def test_tonemap_reference_shares_exposure():
    image = torch.rand(1, 3, 16, 32) * 50 + 1
    assert torch.equal(tonemap_ldr(image, reference=image), tonemap_ldr(image))
    assert torch.allclose(tonemap_ldr(image * 10), tonemap_ldr(image), atol=1e-3)  # 배율을 따로 구하면 밝기 차이가 사라진다
    assert (tonemap_ldr(image * 10, reference=image) > tonemap_ldr(image) + 0.01).all()  # 같은 배율이면 드러난다
