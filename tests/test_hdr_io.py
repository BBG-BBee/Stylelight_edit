import numpy as np
import pytest

from skylibs import ezexr
from utils import hdr_utils
from utils.hdr_utils import read_hdr_cdm2, write_radiance_hdr, read_radiance_view, LUMA_RADIANCE, LUMA_REC709


def test_exr_rgba_roundtrip_drops_alpha(tmp_path):
    rgba = np.random.default_rng(0).uniform(0, 100, (8, 16, 4)).astype(np.float32)
    path = str(tmp_path / 'a.exr')
    ezexr.imwrite(path, rgba)
    assert ezexr.imread(path).shape == (8, 16, 4)
    out = read_hdr_cdm2(path)
    assert out.shape == (8, 16, 3)
    assert np.allclose(out, rgba[..., :3])


def test_exr_rejects_nonfinite(tmp_path):
    rgb = np.ones((4, 8, 3), dtype=np.float32)
    rgb[0, 0, 0] = np.inf
    path = str(tmp_path / 'b.exr')
    ezexr.imwrite(path, rgb)
    with pytest.raises(ValueError):
        read_hdr_cdm2(path)


def test_hdr_roundtrip_is_absolute_and_has_view(tmp_path):
    rgb = np.full((16, 16, 3), 100.0, dtype=np.float32)
    rgb[4, 4] = 5000.0
    path = str(tmp_path / 'c.hdr')
    write_radiance_hdr(path, rgb, view='-vta -vv 180 -vh 180')
    head = open(path, 'rb').read(200)
    assert head.startswith(b'#?RADIANCE\n')
    assert b'FORMAT=32-bit_rle_rgbe' in head
    assert read_radiance_view(path) == '-vta -vv 180 -vh 180'
    back = read_hdr_cdm2(path)
    assert abs(back[0, 0, 1] - 100.0) < 1.0
    assert abs(back[4, 4, 1] - 5000.0) < 50.0


def test_hdr_exposure_is_divided(tmp_path):
    path = str(tmp_path / 'd.hdr')
    write_radiance_hdr(path, np.full((8, 8, 3), 179.0, dtype=np.float32))
    data = open(path, 'rb').read()
    exposed = data.replace(b'#?RADIANCE\n', b'#?RADIANCE\nEXPOSURE=2.0\nEXPOSURE=0.5\nEXPOSURE=2.0\n', 1)
    path2 = str(tmp_path / 'e.hdr')
    open(path2, 'wb').write(exposed)
    assert abs(read_hdr_cdm2(path)[0, 0, 0] - 179.0) < 2.0
    assert abs(read_hdr_cdm2(path2)[0, 0, 0] - 89.5) < 1.0


def test_hdr_luminance_matches_radiance_formula(tmp_path):
    rgb = np.array([[[300.0, 200.0, 800.0]]], dtype=np.float32).repeat(16, 0).repeat(16, 1)
    path = str(tmp_path / 'f.hdr')
    write_radiance_hdr(path, rgb)
    stored = read_hdr_cdm2(path, match_luminance=False) / 179.0
    evalglare_luminance = 179.0 * (stored @ np.array(LUMA_RADIANCE))
    expected = float(rgb[0, 0] @ np.array(LUMA_REC709))
    assert abs(evalglare_luminance[0, 0] - expected) < 0.015 * expected  # RGBE 8비트 가수의 양자화 범위


@pytest.mark.parametrize('color', [(300.0, 200.0, 100.0), (120.0, 200.0, 800.0), (500.0, 10.0, 10.0)])
def test_hdr_read_inverts_write_for_colored_pixels(tmp_path, color):
    rgb = np.array([[color]], dtype=np.float32).repeat(16, 0).repeat(16, 1)
    path = str(tmp_path / 'g.hdr')
    write_radiance_hdr(path, rgb)
    back = read_hdr_cdm2(path)
    y_in, y_out = float(rgb[0, 0] @ np.array(LUMA_REC709)), float(back[0, 0] @ np.array(LUMA_REC709))
    # RGBE는 세 채널이 지수를 공유하므로 채도가 높은 픽셀의 작은 채널은 양자화 오차가 크다
    assert abs(y_out - y_in) < 0.03 * y_in
    assert np.allclose(back[0, 0], rgb[0, 0], rtol=0.03, atol=max(color) / 128)


def test_hdr_read_uses_radiance_luminance_of_foreign_file(tmp_path):
    # 다른 도구가 저장한 Radiance 파일: 파일 값 그대로의 Radiance 휘도가 내부 BT.709 휘도가 되어야 한다
    rgb = np.array([[[300.0, 200.0, 100.0]]], dtype=np.float32).repeat(16, 0).repeat(16, 1)
    path = str(tmp_path / 'h.hdr')
    write_radiance_hdr(path, rgb, match_luminance=False)
    expected = float(rgb[0, 0] @ np.array(LUMA_RADIANCE))
    assert abs(float(read_hdr_cdm2(path)[0, 0] @ np.array(LUMA_REC709)) - expected) < 0.015 * expected


@pytest.mark.parametrize('ext', ['.exr', '.hdr'])
def test_read_is_retried_but_missing_file_is_not(tmp_path, monkeypatch, ext):
    """학습 중 읽기가 잠깐 실패해도 멈추지 않아야 합니다."""
    path = str(tmp_path / f'a{ext}')
    write = ezexr.imwrite if ext == '.exr' else write_radiance_hdr
    write(path, np.full((8, 16, 3), 50.0, dtype=np.float32))
    module, name = (hdr_utils.ezexr, 'imread') if ext == '.exr' else (hdr_utils.hdrio, '_hdr_read')
    original, waits, state = getattr(module, name), [], dict(calls=0, failures=3)

    def flaky(filename):
        state['calls'] += 1
        if state['calls'] <= state['failures']:
            raise OSError('Unable to run decoder')
        return original(filename)

    monkeypatch.setattr(module, name, flaky)
    monkeypatch.setattr(hdr_utils.time, 'sleep', waits.append)
    assert abs(read_hdr_cdm2(path).mean() - 50.0) < 1.0
    assert waits == [1, 2, 4]
    state.update(calls=0, failures=99)
    with pytest.raises(OSError):
        read_hdr_cdm2(path)
    assert state['calls'] == 4
    state.update(calls=0)
    with pytest.raises(OSError):
        read_hdr_cdm2(str(tmp_path / f'missing{ext}'))
    assert state['calls'] == 1
