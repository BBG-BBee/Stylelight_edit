import math

import numpy as np
import pytest

from utils.hdr_utils import nfov_to_erp, erp_to_nfov, log_domain_resize


def test_no_holes_inside_mask_and_centered():
    image = np.full((192, 256, 3), 50.0, dtype=np.float32)
    pano, mask = nfov_to_erp(image, vfov=55.1, erp_h=512)
    assert pano.shape == (512, 1024, 3)
    assert (pano[mask] > 0).all()
    assert (pano[~mask] == 0).all()
    rows, cols = np.nonzero(mask)
    assert abs(cols.mean() - 511.5) < 0.5
    assert abs(rows.mean() - 255.5) < 0.5


@pytest.mark.parametrize('az,expected', [(0.7, 511.5 + 0.7 / (2 * math.pi) * 1024), (-0.5, 511.5 - 0.5 / (2 * math.pi) * 1024)])
def test_azimuth_moves_right(az, expected):
    image = np.ones((192, 256, 3), dtype=np.float32)
    _, mask = nfov_to_erp(image, vfov=55.1, azimuth=az, erp_h=512)
    rows = np.nonzero(mask)[1]
    assert abs(rows.mean() - expected) < 1.0


def test_elevation_moves_up():
    image = np.ones((192, 256, 3), dtype=np.float32)
    _, mask = nfov_to_erp(image, vfov=40.0, elevation=0.3, erp_h=512)
    rows = np.nonzero(mask)[0]
    assert rows.mean() < 255.5 - 0.25 / math.pi * 512


def test_top_of_image_is_up_and_right_is_right():
    image = np.zeros((192, 256, 3), dtype=np.float32)
    image[:40, :] = 1.0   # 위쪽 띠
    image[:, -40:] = 2.0  # 오른쪽 띠
    pano, mask = nfov_to_erp(image, vfov=55.1, erp_h=512)
    rows, cols = np.nonzero(np.abs(pano[..., 0] - 1.0) < 1e-3)
    assert rows.mean() < 255.5
    rows, cols = np.nonzero(np.abs(pano[..., 0] - 2.0) < 1e-3)
    assert cols.mean() > 511.5


def test_non_4_3_aspect_keeps_hfov():
    wide = np.ones((192, 384, 3), dtype=np.float32)
    _, mask = nfov_to_erp(wide, vfov=55.1, erp_h=512)
    cols = np.nonzero(mask[255])[0]
    expected = 2 * math.atan(math.tan(math.radians(55.1) / 2) * 2) / (2 * math.pi) * 1024
    assert abs(len(cols) - expected) < 3


def test_roundtrip_with_erp_to_nfov():
    lat = (np.arange(512) + 0.5) / 512
    lon = (np.arange(1024) + 0.5) / 1024
    pano = (np.sin(lon * 12)[None, :] * np.cos(lat * 8)[:, None] + 2)[..., None].repeat(3, 2).astype(np.float32)
    crop = erp_to_nfov(pano, vfov=55.1, azimuth=0.4, elevation=-0.1, size=(192, 256))
    back, mask = nfov_to_erp(crop, vfov=55.1, azimuth=0.4, elevation=-0.1, erp_h=512)
    inner = mask & np.roll(np.roll(mask, 3, 0), 3, 1) & np.roll(np.roll(mask, -3, 0), -3, 1)
    assert np.abs(back[inner] - pano[inner]).mean() < 5e-3


def test_large_input_is_downscaled_with_log_resize():
    image = np.full((1500, 2000, 3), 100.0, dtype=np.float32)
    pano, mask = nfov_to_erp(image, vfov=55.1, erp_h=512)
    assert abs(pano[mask].mean() - 100.0) < 0.01


def test_log_domain_resize_handles_negative_and_is_below_linear():
    image = np.full((64, 128, 3), 100.0, dtype=np.float32)
    image[10, 10] = 1e5
    image[20, 20] = -5.0
    out = log_domain_resize(image, 16, 32)
    assert np.isfinite(out).all() and out.min() >= 0
    assert out.mean() <= np.maximum(image, 0).mean()
