import os

import numpy as np
import pytest
import torch

from inference.super_resolution import HDRUpscaler, energy_backprojection, verify_luminance_preservation

SWINIR_WEIGHTS = os.environ.get('SWINIR_WEIGHTS')


def hdr_image(size=32):
    torch.manual_seed(0)
    image = torch.rand(1, 3, size, size) * 5
    image[..., 10:14, 10:14] = 5e4
    image[..., 20:24, :8] = 0
    return image


def test_mode_none_returns_input():
    image = hdr_image()
    assert HDRUpscaler(mode='none')(image) is image


def test_bicubic_no_negative_and_energy_preserved():
    image = hdr_image()
    upscaled = HDRUpscaler(mode='bicubic')(image)
    assert upscaled.shape[2:] == (64, 64)
    assert upscaled.min() >= 0
    check = verify_luminance_preservation(image, upscaled)
    assert check['energy_error'] < 1e-3
    assert check['block_error_p99'] < 1e-2
    assert check['preserved']


def test_backprojection_matches_blocks():
    image = hdr_image()
    upscaled = torch.rand(1, 3, 64, 64) * 100
    result = energy_backprojection(upscaled, image, 2)
    mean = torch.nn.functional.avg_pool2d(result, 2)
    assert torch.allclose(mean, image, rtol=1e-3, atol=1e-3)


def test_backprojection_fills_empty_blocks():
    image = torch.full((1, 3, 4, 4), 7.0)
    result = energy_backprojection(torch.zeros(1, 3, 8, 8), image, 2)
    assert torch.allclose(result, torch.full_like(result, 7.0))


def test_verify_detects_energy_loss():
    image = hdr_image()
    upscaled = HDRUpscaler(mode='bicubic')(image) * 0.5
    check = verify_luminance_preservation(image, upscaled)
    assert check['energy_error'] > 0.4
    assert not check['preserved']


def test_swinir_requires_weights():
    with pytest.raises(ValueError):
        HDRUpscaler(mode='swinir', device='cpu')
    with pytest.raises(FileNotFoundError):
        HDRUpscaler(mode='swinir', model_path='/nonexistent/swinir.pth', device='cpu')


def test_unknown_mode():
    with pytest.raises(ValueError):
        HDRUpscaler(mode='nearest')


def test_swinir_real_weights_cpu():
    if SWINIR_WEIGHTS is None or not os.path.isfile(SWINIR_WEIGHTS):
        pytest.skip('SWINIR_WEIGHTS가 지정되지 않음')
    upscaler = HDRUpscaler(mode='swinir', model_path=SWINIR_WEIGHTS, device='cpu')
    image = hdr_image(size=30)  # window_size 8의 배수가 아닌 크기도 처리해야 한다
    with torch.no_grad():
        upscaled = upscaler(image)
    assert upscaled.shape[2:] == (60, 60)
    assert upscaled.min() >= 0
    assert np.isfinite(upscaled.numpy()).all()
    check = verify_luminance_preservation(image, upscaled)
    assert check['energy_error'] < 0.01, check
