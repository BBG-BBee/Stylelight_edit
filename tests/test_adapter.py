import copy
import pickle

import pytest
import torch

from conftest import make_G
from training import s2r_adapter as sa


def adapted(res=32, r2=16, **kwargs):
    G = make_G(res=res).eval()
    G_orig = copy.deepcopy(G)
    sa.apply_s2r_adapter_to_generator(G, r1=1, r2=r2, **kwargs)
    sa.freeze_non_adapter_parameters(G)
    return G, G_orig


def run(G, seed=0):
    torch.manual_seed(seed)
    z = torch.randn(2, 32)
    return G.synthesis(G.mapping(z, None).detach(), noise_mode='const')


def test_initial_output_is_identical():
    G, G_orig = adapted()
    assert torch.equal(run(G), run(G_orig))


def test_applies_to_every_affine_and_includes_torgb():
    G, _ = adapted()
    names = [name for name, _, _ in sa.get_adapter_scales(G)]
    assert names and all(name.endswith('affine') for name in names)
    assert any('torgb' in name for name in names)
    assert not any('mapping' in name for name in names)


def test_only_adapter_params_receive_updates():
    G, _ = adapted()
    params = sa.get_s2r_adapter_parameters(G)
    ids = {id(p) for p in params}
    before = {name: p.clone() for name, p in G.named_parameters()}
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=1e-2)
    for _ in range(3):
        opt.zero_grad()
        run(G).mean().backward()
        opt.step()
    changed = 0
    for name, p in G.named_parameters():
        if id(p) in ids:
            changed += int(not torch.equal(before[name], p))
        else:
            assert torch.equal(before[name], p), name
    assert changed > 0


def test_rank_is_clamped_to_layer_size():
    G, _ = adapted(r2=128)
    for m in G.modules():
        if isinstance(m, sa.S2RAdapterFullyConnected):
            assert m.r2 <= min(m.in_features, m.out_features)
            assert m.adapter_up2.weight.shape[1] == m.r2


def test_double_application_is_rejected():
    G, _ = adapted()
    with pytest.raises(ValueError):
        sa.apply_s2r_adapter_to_generator(G)


def test_no_matching_layer_is_rejected():
    with pytest.raises(ValueError):
        sa.apply_s2r_adapter_to_generator(make_G(res=32), target_modules=['nothing'])


def test_scale_assignment_works_when_learnable():
    G, _ = adapted()
    n_before = len(sa.get_s2r_adapter_parameters(G))
    sa.make_scales_learnable(G)
    params = sa.get_s2r_adapter_parameters(G)
    assert len(params) > n_before
    sa.set_adapter_scales(G, 0.7, 1.3)  # 예전에는 Parameter에 float를 대입해 TypeError가 났다
    assert all(abs(s1 - 0.7) < 1e-6 and abs(s2 - 1.3) < 1e-6 for _, s1, s2 in sa.get_adapter_scales(G))
    assert sum(isinstance(p, torch.nn.Parameter) for p in params) == len(params)


def test_scale_changes_output_only_after_training_adapter():
    G, _ = adapted()
    ref = run(G)
    sa.set_adapter_scales(G, 0.0, 0.0)
    assert torch.equal(run(G), ref)  # up 가중치가 0이면 스케일과 무관
    sa.set_adapter_scales(G, 1.0, 1.0)
    with torch.no_grad():
        for m in G.modules():
            if isinstance(m, sa.S2RAdapterFullyConnected):
                m.adapter_up1.weight.fill_(0.05)
    changed = run(G)
    assert not torch.equal(changed, ref)
    sa.set_adapter_scales(G, 0.0, 1.0)
    assert torch.allclose(run(G), ref, atol=1e-5)


def test_merge_matches_adapter_output():
    G, _ = adapted()
    with torch.no_grad():
        for m in G.modules():
            if isinstance(m, sa.S2RAdapterFullyConnected):
                m.adapter_up1.weight.normal_(std=0.02)
                m.adapter_up2.weight.normal_(std=0.02)
    sa.set_adapter_scales(G, 0.8, 1.2)
    merged = sa.merge_adapter_weights(G)
    assert not sa.get_s2r_adapter_parameters(merged)
    assert torch.allclose(run(merged), run(G), atol=1e-4, rtol=1e-4)


def test_pickle_roundtrip_keeps_structure_and_output():
    G, _ = adapted()
    with torch.no_grad():
        for m in G.modules():
            if isinstance(m, sa.S2RAdapterFullyConnected):
                m.adapter_up1.weight.fill_(0.01)
    sa.make_scales_learnable(G)
    loaded = pickle.loads(pickle.dumps(G))
    assert len(sa.get_s2r_adapter_parameters(loaded)) == len(sa.get_s2r_adapter_parameters(G))
    assert torch.equal(run(loaded), run(G))
    assert torch.equal(run(copy.deepcopy(G)), run(G))


def test_parameter_ratio_is_reported():
    G, _ = adapted(r2=8)
    adapter, total, _ = sa.count_s2r_adapter_parameters(G)
    assert 0 < adapter < total


def test_uncertainty_is_bounded_and_scales_follow_formula():
    outputs = [torch.zeros(1, 3, 4, 8), torch.ones(1, 3, 4, 8)]
    u, var = sa.compute_uncertainty_from_outputs(outputs, uncertainty_scale=1.0)
    assert abs(u.item() - 0.5) < 1e-6 and var.shape == (1, 3, 4, 8)
    assert sa.compute_uncertainty_from_outputs([x * 1000 for x in outputs])[0].item() == 0.5
    weight = torch.zeros(1, 1, 4, 8)
    weight[:, :, :, 0] = 1
    varying = [torch.zeros(1, 3, 4, 8), torch.zeros(1, 3, 4, 8)]
    varying[1][:, :, :, 4:] = 1
    assert sa.compute_uncertainty_from_outputs(varying, weight=weight)[0].item() == 0
    assert sa.adaptive_scale_from_uncertainty(0.3) == pytest.approx((0.7, 1.3))
    G, _ = adapted()
    sa.set_adapter_scales(G, 2.0, 0.5)
    sa.apply_adaptive_scales(G, 0.5)
    assert all(abs(s1 - 1.0) < 1e-6 and abs(s2 - 0.75) < 1e-6 for _, s1, s2 in sa.get_adapter_scales(G))
