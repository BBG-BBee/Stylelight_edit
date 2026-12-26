import math

import numpy as np
import pytest

from utils.hdr_utils import focal_to_vfov, nfov_to_erp, erp_to_nfov, log_domain_resize, photo_border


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


@pytest.mark.parametrize('aspect,expected', [(4 / 3, 58.9), (3 / 4, 73.9), (3 / 2, 55.1), (2 / 3, 76.1)])
def test_focal_to_vfov_follows_aspect(aspect, expected):
    assert focal_to_vfov(23, aspect) == pytest.approx(expected, abs=0.05)


def test_focal_to_vfov_defaults_to_4_3():
    assert focal_to_vfov(23) == focal_to_vfov(23, 4 / 3)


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


def test_linear_downscale_keeps_small_light_energy():
    """덮어쓰기용 선형 축소는 작은 광원의 에너지를 지키고, 로그 축소는 어둡게 만듭니다."""
    image = np.full((1536, 2048, 3), 50.0, dtype=np.float32)
    image[700:712, 1000:1012] = 20000.0
    log_pano, mask = nfov_to_erp(image, vfov=58.9, erp_h=512)
    linear_pano, linear_mask = nfov_to_erp(image, vfov=58.9, erp_h=512, linear=True)
    assert np.array_equal(mask, linear_mask)
    weight = np.cos(np.pi / 2 - (np.arange(512) + 0.5) / 512 * np.pi)[:, None] * mask
    excess = lambda pano: ((pano[..., 0] - 50.0) * weight).sum()
    tan_v = np.tan(np.radians(58.9) / 2)
    pixel = (2 * tan_v / 1536) ** 2  # 화면 중앙 근처 원본 한 픽셀의 입체각
    exact = (20000.0 - 50.0) * 144 * pixel / (np.pi / 512) ** 2
    assert abs(excess(linear_pano) / exact - 1) < 0.1
    assert excess(log_pano) < 0.6 * exact


def test_log_domain_resize_handles_negative_and_is_below_linear():
    image = np.full((64, 128, 3), 100.0, dtype=np.float32)
    image[10, 10] = 1e5
    image[20, 20] = -5.0
    out = log_domain_resize(image, 16, 32)
    assert np.isfinite(out).all() and out.min() >= 0
    assert out.mean() <= np.maximum(image, 0).mean()


def _photo(shape=(768, 1024)):
    rows, cols = np.meshgrid(np.linspace(0, 6, shape[0]), np.linspace(0, 8, shape[1]), indexing='ij')
    return (np.exp(2 + np.sin(rows) + np.cos(cols))[..., None] * np.ones(3)).astype(np.float32)


def test_photo_border_is_only_zeros_connected_to_the_edge():
    image = _photo()
    assert not photo_border(image).any()
    image[:20] = 0                  # 테두리
    image[20:60, :10] = 0           # 테두리와 이어진 0
    image[300:340, 400:460] = 0     # 안쪽 그림자
    border = photo_border(image)
    assert border[:20].all() and border[20:60, :10].all() and border.sum() == 20 * 1024 + 40 * 10


@pytest.mark.parametrize('shape', [(768, 1024), (96, 128)])  # 축소하는 크기와 하지 않는 크기
@pytest.mark.parametrize('linear', [False, True])
def test_black_border_is_left_out_of_mask_without_darkening_the_rest(shape, linear):
    image = _photo(shape)
    clean, clean_mask = nfov_to_erp(image, vfov=58.9, erp_h=512, linear=linear)
    k = shape[0] * 3 // 100 + 1
    image[:k] = image[-k:] = image[:, :k] = image[:, -k:] = 0
    pano, mask = nfov_to_erp(image, vfov=58.9, erp_h=512, linear=linear)
    assert (mask <= clean_mask).all() and 0.75 < mask.sum() / clean_mask.sum() < 0.95
    assert (pano[~mask] == 0).all()
    assert np.abs(pano[mask] / clean[mask] - 1).max() < 0.1


def test_inner_shadow_stays_in_mask_and_does_not_drag_the_log_mean():
    image = _photo()
    clean, clean_mask = nfov_to_erp(image, vfov=58.9, erp_h=512)
    image[::10, ::10] = 0           # 흩어진 0 (1%)
    image[300:400, 400:500] = 0     # 통째로 0인 그림자
    border = photo_border(image)
    pano, mask = nfov_to_erp(image, vfov=58.9, erp_h=512)
    linear, linear_mask = nfov_to_erp(image, vfov=58.9, erp_h=512, linear=True)
    assert border.mean() < 0.001 and np.array_equal(mask, clean_mask) and np.array_equal(mask, linear_mask)
    lit = mask & (pano[..., 0] > 0)
    assert np.abs(pano[lit] / clean[lit] - 1).max() < 0.1
    shadow = mask & ~lit
    assert 0.01 < shadow.sum() / mask.sum() < 0.03
    assert np.median(linear[shadow]) == 0
