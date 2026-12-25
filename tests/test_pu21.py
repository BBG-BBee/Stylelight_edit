import pytest
import torch

from training.pu21 import PU21Encoder, PU21_NORM, PU21_PEAK


@pytest.mark.parametrize('lum,value', [(0.005, 0.0), (1, 36.54), (10, 123.65), (100, 256.38), (300, 331.14), (1000, 420.10), (10000, 595.39)])
def test_official_values(lum, value):
    assert abs(PU21Encoder()(torch.tensor(float(lum), dtype=torch.float64)).item() - value) < 0.02


def test_constants():
    enc = PU21Encoder()
    assert abs(enc(torch.tensor(100.0)).item() - PU21_NORM) < 0.01
    assert abs(enc(torch.tensor(1e4)).item() - PU21_PEAK) < 0.05


def test_clamp_and_extrapolation():
    assert PU21Encoder()(torch.tensor(1e5)).item() == PU21Encoder()(torch.tensor(1e4)).item()
    ext = PU21Encoder(extrapolate=True)
    assert abs(ext.slope_at_max - 69.93) < 0.05
    assert abs(ext(torch.tensor(1e5, dtype=torch.float64)).item() - (595.39 + 69.93 * 2.302585)) < 0.3


def test_extrapolation_is_c1_and_has_gradient_above_max():
    ext = PU21Encoder(extrapolate=True)
    x = torch.tensor([9999.0, 10001.0, 1e5], dtype=torch.float64, requires_grad=True)
    y = ext(x)
    y.sum().backward()
    assert x.grad[2] > 0
    below = 1 / 9999.0
    above = 1 / 10001.0
    assert abs(x.grad[0].item() / below - x.grad[1].item() / above) / (x.grad[1].item() / above) < 0.01


def test_inverse_roundtrip():
    enc = PU21Encoder()
    x = torch.tensor([0.01, 1.0, 100.0, 1000.0, 9000.0], dtype=torch.float64)
    assert (torch.abs(enc.inverse(enc(x)) / x - 1) < 1e-3).all()


def test_no_nan_gradient_at_zero():
    enc = PU21Encoder(extrapolate=True)
    x = torch.tensor([0.0, 1e-8, 1.0], requires_grad=True)
    enc(x).sum().backward()
    assert torch.isfinite(x.grad).all()
