import copy

import pytest
import torch

from conftest import make_D, make_G
from training import s2r_adapter as sa
from training.loss import PhysicalLoss, Stage2Loss

DEVICE = torch.device('cpu')


class StubConsistency(torch.nn.Module):
    """LPIPS 가중치 다운로드 없이 호출 인자를 검사합니다."""
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, ref, cur):
        self.calls.append((ref.detach().clone(), cur.detach().clone()))
        return (ref - cur).abs().mean()


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr('training.loss.ConsistencyLoss', lambda lpips_net='alex': StubConsistency())
    G1 = make_G().eval().requires_grad_(False)
    G = copy.deepcopy(G1).requires_grad_(False)
    sa.apply_s2r_adapter_to_generator(G, r1=1, r2=8)
    sa.freeze_non_adapter_parameters(G)
    G.mapping.eval()
    D = make_D().train().requires_grad_(False)
    loss = Stage2Loss(device=DEVICE, G_mapping=G.mapping, G_synthesis=G.synthesis, D=D, G_stage1=G1, r1_gamma=1.0)
    return G1, G, D, loss


def make_pair(n=2):
    valid = torch.ones(n, 1, 64, 128)
    valid[:, :, 58:] = 0
    img = torch.rand(n, 3, 64, 128) * 500 * valid
    return dict(w=torch.randn(n, 32), log_s=torch.zeros(n), img=img, valid=valid, valid_d=valid.clone()), img


def step(loss, phase, pair, real, n=2):
    loss.accumulate_gradients(phase, real, torch.zeros(n, 0), torch.randn(n, 32), torch.zeros(n, 0), sync=True, gain=1, pair=pair)


def test_gboth_updates_only_adapters_and_reports_all_terms(setup):
    G1, G, D, loss = setup
    params = sa.get_s2r_adapter_parameters(G)
    for p in params:
        p.requires_grad_(True)
    pair, real = make_pair()
    step(loss, 'Gboth', pair, real)
    ids = {id(p) for p in params}
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in params)
    for p in G.parameters():
        if id(p) not in ids:
            assert p.grad is None
    assert all(p.grad is None for p in D.parameters())
    assert len(loss.consistency_loss.calls) == 1


def test_consistency_uses_same_ws_for_stage1_and_current(setup):
    G1, G, D, loss = setup
    for p in sa.get_s2r_adapter_parameters(G):
        p.requires_grad_(True)
    pair, real = make_pair()
    step(loss, 'Gboth', pair, real)
    ref, cur = loss.consistency_loss.calls[0]
    assert torch.allclose(ref, cur, atol=1e-5)  # 어댑터 초기값이면 같은 w에서 출력이 같다


def test_stage1_generator_stays_frozen(setup):
    G1, G, D, loss = setup
    before = copy.deepcopy(G1.state_dict())
    params = sa.get_s2r_adapter_parameters(G)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=0.01)
    pair, real = make_pair()
    step(loss, 'Gboth', pair, real)
    opt.step()
    for key, value in G1.state_dict().items():
        assert torch.equal(value, before[key])
    assert all(p.grad is None for p in G1.parameters())


@pytest.mark.parametrize('phase', ['Dmain', 'Dreg'])
def test_discriminator_phases_are_finite_and_g_has_no_grad(setup, phase):
    G1, G, D, loss = setup
    D.requires_grad_(True)
    pair, real = make_pair()
    step(loss, phase, pair, real)
    grads = [p.grad for p in D.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert all(p.grad is None for p in G.parameters())


def test_lphys_uses_pair_exposure_and_mask(setup):
    G1, G, D, loss = setup
    w = torch.randn(1, 32)
    with torch.no_grad():
        out = G.synthesis(w.unsqueeze(1).repeat([1, G.num_ws, 1]), noise_mode='const')
    valid = torch.ones(1, 1, 64, 128)
    target = out * 3.0
    assert PhysicalLoss()(out * 3.0, target, valid).item() == 0
    assert PhysicalLoss()(out, target, valid).item() > 0


def test_lphys_decreases_when_training_adapters(setup):
    G1, G, D, loss = setup
    params = sa.get_s2r_adapter_parameters(G)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=0.01)
    pair, real = make_pair(1)
    pair['img'] = torch.full_like(pair['img'], 500.0) * pair['valid']
    w = pair['w'].unsqueeze(1).repeat([1, G.num_ws, 1])
    phys = PhysicalLoss()
    first = phys(G.synthesis(w, noise_mode='const'), pair['img'], pair['valid']).item()
    for _ in range(40):
        opt.zero_grad()
        phys(G.synthesis(w, noise_mode='const'), pair['img'], pair['valid']).backward()
        opt.step()
    assert phys(G.synthesis(w, noise_mode='const'), pair['img'], pair['valid']).item() < 0.7 * first


def test_d_input_masks_fake_like_real(setup):
    G1, G, D, loss = setup
    seen = []
    original = loss.run_D
    loss.run_D = lambda img, c, sync: (seen.append(img.detach().clone()), original(img, c, sync))[1]
    D.requires_grad_(True)
    pair, real = make_pair()
    step(loss, 'Dmain', pair, real)
    fake_d, real_d = seen
    hole = pair['valid_d'] == 0
    assert (fake_d[hole.expand_as(fake_d)] == -1).all()
    assert (real_d[hole.expand_as(real_d)] == -1).all()


def test_pair_is_required(setup):
    with pytest.raises(AssertionError):
        setup[3].accumulate_gradients('Gboth', torch.zeros(1, 3, 64, 128), torch.zeros(1, 0), torch.randn(1, 32), torch.zeros(1, 0), sync=True, gain=1)
