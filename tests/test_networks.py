import pytest
import torch

from conftest import make_D, make_G
from training.networks import MinibatchStdLayer


def test_generator_output_is_nonnegative_and_finite():
    img = make_G().eval()(torch.randn(4, 32), None, noise_mode='const')
    assert img.shape == (4, 3, 64, 128)
    assert img.min() >= 0 and torch.isfinite(img).all()


def test_softplus_is_applied_once_on_the_final_sum():
    G = make_G(output_scale=1.0).eval()
    z = torch.randn(2, 32)
    ws = G.mapping(z, None)
    out = G.synthesis(ws, noise_mode='const')
    G.synthesis.hdr_mode = False
    raw = G.synthesis(ws, noise_mode='const')
    assert (raw < 0).any()
    assert torch.allclose(out, torch.nn.functional.softplus(raw), atol=1e-5)


def test_output_scale_multiplies():
    G = make_G(output_scale=1.0).eval()
    ws = G.mapping(torch.randn(1, 32), None)
    a = G.synthesis(ws, noise_mode='const')
    G.synthesis.output_scale = 10.0
    assert torch.allclose(G.synthesis(ws, noise_mode='const'), a * 10, rtol=1e-5)


@pytest.mark.parametrize('n', [1, 2, 3, 4, 5, 6, 7, 8])
def test_mbstd_all_batch_sizes(n):
    x = torch.randn(n, 8, 4, 8)
    assert MinibatchStdLayer(group_size=4)(x).shape == (n, 9, 4, 8)


def test_mbstd_assigns_group_to_its_members():
    layer = MinibatchStdLayer(group_size=2)
    x = torch.zeros(4, 1, 1, 1)
    x[1] = 10.0  # 그룹 (0, 2)와 (1, 3)이 아니라 공식 구현의 [G n ...] 배치에서 분산은 열 단위로 계산된다.
    y = layer(x)[:, 1, 0, 0]
    assert y[0] == y[2] and y[1] == y[3] and y[1] > y[0]


def test_discriminator_accepts_generator_output():
    G = make_G()
    D = make_D()
    logits = D(G(torch.randn(4, 32), None), None)
    assert logits.shape == (4, 1)
