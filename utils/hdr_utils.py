"""HDR 이미지 처리 유틸리티"""
import math
import os

import numpy as np
import cv2

from skylibs import ezexr, hdrio


# Radiance 규약: 휘도(cd/m²) = 179 × (0.265R + 0.670G + 0.065B), 픽셀 단위는 W/sr/m²
WHITE_EFFICACY = 179.0
LUMA_REC709 = (0.2126, 0.7152, 0.0722)
LUMA_RADIANCE = (0.265, 0.670, 0.065)


def log_domain_resize(image_hdr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """
    로그 도메인에서 HDR 이미지 리사이즈 (기하평균 기반)

    log(image + eps) → cv2.resize(INTER_AREA) → exp(result) - eps

    링잉이 없고, 기존 Laval 데이터(512×1024)와 같은 방식이라 프로젝트 전체에서 이 함수로 통일한다.

    주의: 기하평균은 산술평균보다 항상 작거나 같으므로 휘도 에너지와 피크가 줄어든다.
    Laval 전체 해상도 56장(이상치 표본)을 512×1024로 줄인 측정에서 선형 INTER_AREA 대비
    ΔEv 중앙값 -6.34%(잡음을 줄여도 -4.46%), 눈부심 구간 에너지 유지율 0.697(선형 0.957),
    피크 유지율 0.446(선형 0.509)이었다. 같은 방식으로 만든 정답과 비교하면 이 편향은
    ΔEv에 드러나지 않는다.

    Args:
        image_hdr: (H, W, C) FP32 HDR 이미지, 값 >= 0
        target_h: 목표 높이
        target_w: 목표 너비

    Returns:
        (target_h, target_w, C) FP32 리사이즈된 HDR 이미지
    """
    eps = 1e-6
    log_img = np.log(np.maximum(image_hdr, 0.0) + eps)
    log_resized = cv2.resize(log_img, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return np.maximum(np.exp(log_resized) - eps, 0.0)


def focal_to_vfov(focal_mm: float, sensor_height: float = 24.0) -> float:
    """
    초점거리(mm)에서 수직 화각(°)을 계산

    Args:
        focal_mm: 렌즈 초점거리 (mm, 풀프레임 환산)
        sensor_height: 센서 세로 크기 (mm, 기본값: 풀프레임 24mm)

    Returns:
        vfov: 수직 화각 (도)
    """
    return 2 * math.degrees(math.atan(sensor_height / (2 * focal_mm)))


def _convert_luma(rgb: np.ndarray, source: tuple, target: tuple) -> np.ndarray:
    """target 계수로 계산한 휘도가 source 계수로 계산한 휘도와 같아지도록 픽셀별로 배율을 곱한다."""
    y_source = rgb @ np.array(source, dtype=np.float32)
    y_target = rgb @ np.array(target, dtype=np.float32)
    ratio = np.where(y_target > 1e-12, y_source / np.maximum(y_target, 1e-12), 1.0)
    return rgb * ratio[..., None]


def read_hdr_cdm2(path: str, match_luminance: bool = True) -> np.ndarray:
    """
    HDR 파일을 읽어 cd/m² 단위의 (H, W, 3) RGB float32로 반환한다.

    EXR은 값이 이미 cd/m²라고 가정한다. Radiance(.hdr, .pic)는 EXPOSURE를 되돌린 뒤 179를 곱한다.
    알파 채널은 버리고, 비유한값이 있으면 오류를 낸다.

    Args:
        path: 입력 경로
        match_luminance: True면 BT.709 휘도가 파일의 Radiance 휘도와 같도록 픽셀별로 보정한다.
            write_radiance_hdr의 역변환이다. False면 파일 값에 179만 곱한다. Radiance 파일에만 적용된다.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == '.exr':
        rgb = ezexr.imread(path)
    elif ext in ('.hdr', '.pic'):
        rgb = hdrio._hdr_read(path) * WHITE_EFFICACY
        if match_luminance:
            rgb = _convert_luma(rgb, LUMA_RADIANCE, LUMA_REC709)
    else:
        raise ValueError(f'지원하지 않는 HDR 형식입니다: {path}')

    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim == 2:
        rgb = rgb[..., None]
    if rgb.shape[2] == 1:
        rgb = np.repeat(rgb, 3, axis=2)
    rgb = rgb[..., :3]
    if not np.isfinite(rgb).all():
        raise ValueError(f'비유한값이 있습니다: {path}')
    return np.maximum(rgb, 0.0)


def write_radiance_hdr(path: str, rgb_cdm2: np.ndarray, view: str = None, match_luminance: bool = True) -> None:
    """
    cd/m² 단위 RGB를 Radiance .hdr로 저장한다 (EXPOSURE 없음, 픽셀 = W/sr/m²).

    Args:
        path: 출력 경로
        rgb_cdm2: (H, W, 3) RGB, cd/m²
        view: VIEW 헤더 값 (예: '-vta -vv 180 -vh 180'). None이면 넣지 않는다.
        match_luminance: True면 Radiance 계수로 계산한 휘도가 BT.709 휘도와 같도록 픽셀별로 보정한다.
    """
    rgb = np.maximum(np.asarray(rgb_cdm2, dtype=np.float32), 0.0)
    if match_luminance:
        rgb = _convert_luma(rgb, LUMA_REC709, LUMA_RADIANCE)
    rgb = rgb / WHITE_EFFICACY

    ok, encoded = cv2.imencode('.hdr', rgb[..., ::-1].astype(np.float32))
    if not ok:
        raise IOError(f'.hdr 인코딩에 실패했습니다: {path}')

    data = encoded.tobytes()
    header_end = data.index(b'\n\n')
    header = data[:header_end].split(b'\n')
    header[0] = b'#?RADIANCE'
    if view is not None:
        header.append(b'VIEW= ' + view.encode('ascii'))
    with open(path, 'wb') as f:
        f.write(b'\n'.join(header) + data[header_end:])


def read_radiance_view(path: str) -> str:
    """Radiance 헤더의 VIEW 값을 반환한다. 없으면 None."""
    with open(path, 'rb') as f:
        for _ in range(1024):
            line = f.readline(4096)
            if not line or not line.strip():
                return None
            if line.startswith(b'VIEW='):
                return line.split(b'=', 1)[1].strip().decode('ascii')
    return None


#----------------------------------------------------------------------------
# NFoV와 ERP 사이의 기하 변환.
# 규약: 파노라마 가운데 열이 방위 0, 위쪽 행이 천정. 방향 벡터는 (오른쪽, 위, 정면).
# azimuth(+오른쪽), elevation(+위), roll(+카메라 시계 방향)은 모두 라디안이다.

def _camera_axes(azimuth: float, elevation: float, roll: float):
    ca, sa, ce, se = math.cos(azimuth), math.sin(azimuth), math.cos(elevation), math.sin(elevation)
    forward = np.array([ce * sa, se, ce * ca])
    right = np.array([ca, 0.0, -sa])
    up = np.array([-se * sa, ce, -se * ca])
    cr, sr = math.cos(roll), math.sin(roll)
    return right * cr - up * sr, right * sr + up * cr, forward


def erp_directions(height: int, width: int) -> np.ndarray:
    """ERP 픽셀 중심의 단위 방향 벡터 (H, W, 3)."""
    lat = math.pi / 2 - (np.arange(height) + 0.5) / height * math.pi
    lon = (np.arange(width) + 0.5) / width * 2 * math.pi - math.pi
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    return np.stack([np.cos(lat_grid) * np.sin(lon_grid), np.sin(lat_grid), np.cos(lat_grid) * np.cos(lon_grid)], axis=-1)


def nfov_to_erp(image: np.ndarray, vfov: float, azimuth: float = 0.0, elevation: float = 0.0,
                roll: float = 0.0, erp_h: int = 512):
    """
    NFoV 이미지를 ERP에 inverse mapping으로 배치한다. 마스크 안에는 구멍이 없다.

    입력이 ERP 해상도보다 촘촘하면 같은 각해상도로 먼저 log_domain_resize 한다.

    Args:
        image: (H, W, 3) 원근 영상 (cd/m²)
        vfov: 수직 화각 (도). 수평 화각은 입력 비율에서 계산한다.
        azimuth, elevation, roll: 카메라 방향 (라디안)
        erp_h: ERP 높이 (너비는 2배)

    Returns:
        pano: (erp_h, 2*erp_h, 3) float32, 마스크 밖은 0
        mask: (erp_h, 2*erp_h) bool
    """
    in_h, in_w = image.shape[:2]
    aspect = in_w / in_h
    tan_v = math.tan(math.radians(vfov) / 2)
    tan_h = tan_v * aspect

    target_h = max(2, int(round(2 * tan_v * erp_h / math.pi)))
    if in_h > target_h:
        target_w = max(2, int(round(target_h * aspect)))
        image = log_domain_resize(image, target_h, target_w)
        in_h, in_w = image.shape[:2]

    right, up, forward = _camera_axes(azimuth, elevation, roll)
    dirs = erp_directions(erp_h, 2 * erp_h)
    xc, yc, zc = dirs @ right, dirs @ up, dirs @ forward

    safe_z = np.where(zc > 1e-6, zc, 1e-6)
    nx = xc / safe_z / tan_h
    ny = yc / safe_z / tan_v
    mask = (zc > 1e-6) & (np.abs(nx) <= 1.0) & (np.abs(ny) <= 1.0)

    map_x = ((nx + 1) / 2 * in_w - 0.5).astype(np.float32)
    map_y = ((1 - ny) / 2 * in_h - 0.5).astype(np.float32)
    pano = cv2.remap(image.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    pano = pano * mask[..., None]
    return pano.astype(np.float32), mask


def erp_to_nfov(pano: np.ndarray, vfov: float, azimuth: float = 0.0, elevation: float = 0.0,
                roll: float = 0.0, size: tuple = (192, 256)) -> np.ndarray:
    """
    ERP에서 원근 영상을 잘라낸다. 평가에서 NFoV 입력을 시뮬레이션할 때 쓴다.

    Args:
        pano: (H, 2H, 3) ERP (cd/m²)
        vfov: 수직 화각 (도)
        azimuth, elevation, roll: 카메라 방향 (라디안)
        size: 출력 (높이, 너비)

    Returns:
        (높이, 너비, 3) float32
    """
    out_h, out_w = size
    tan_v = math.tan(math.radians(vfov) / 2)
    tan_h = tan_v * out_w / out_h

    ny = 1 - (np.arange(out_h) + 0.5) / out_h * 2
    nx = (np.arange(out_w) + 0.5) / out_w * 2 - 1
    nx_grid, ny_grid = np.meshgrid(nx, ny)

    right, up, forward = _camera_axes(azimuth, elevation, roll)
    dirs = nx_grid[..., None] * tan_h * right + ny_grid[..., None] * tan_v * up + forward
    dirs = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)

    H, W = pano.shape[:2]
    lat = np.arcsin(np.clip(dirs[..., 1], -1, 1))
    lon = np.arctan2(dirs[..., 0], dirs[..., 2])
    map_x = ((lon + math.pi) / (2 * math.pi) * W - 0.5).astype(np.float32)
    map_y = ((math.pi / 2 - lat) / math.pi * H - 0.5).astype(np.float32)
    return cv2.remap(pano.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(np.float32)
