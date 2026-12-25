"""
Stage 1 혼합 데이터 준비 도구

작업 순서:
    1. select-realsee, select-structured3d: 변환 대상 선별 (CSV)
    2. extract-realsee: 선별한 Realsee3D JPG 추출
    3. 사용자가 LDR을 pseudo-HDR로 변환해 raw/ 아래에 둔다
    4. ingest: 검증, 512×1024 리사이즈, 스케일 산출, manifest.csv 생성

사용자 입력 규격 (raw/):
    raw/structured3d/<scene>__<room>.exr
    raw/realsee/<scene>__<vp>.exr
    raw/real/<임의이름>.exr
    raw/conversion.json   # 소스별 모델, 커밋, 가중치 sha256, 입력 해상도, 입력 인코딩
    선형 RGB(감마 없음), 2:1 비율, 높이 512 이상, 모델 원출력(임의 게인 없음)

사용법:
    python prepare_stage1.py select-realsee --zip_glob '<dir>/synthetic_scene_pack.zip.*' --out selection/realsee.csv
    python prepare_stage1.py extract-realsee --selection selection/realsee.csv --zip_glob '<...>' --out ldr/realsee
    python prepare_stage1.py select-structured3d --root <S3D> --out selection/structured3d.csv
    python prepare_stage1.py ingest --raw_root raw --selection_dir selection --laval_root <laval> \
        --laval_split data_splits/laval_split.json --out_root stage1_root --pilot 100
"""

import csv
import errno
import glob
import io
import json
import math
import os
import re
import struct
import time
import sys
import zipfile
import zlib
from pathlib import Path

os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')

import click
import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from skylibs import ezexr
from utils.hdr_utils import log_domain_resize, LUMA_REC709

PSEUDO_SOURCES = ('structured3d', 'realsee')
ALL_SOURCES = PSEUDO_SOURCES + ('real',)
PRESENT_THRESHOLD = 1e-6
HIST_EDGES = np.linspace(-5.0, 7.0, 193)    # log10(Y), 1/16 decade
REALSEE_FILE_RE = re.compile(r'^synthetic_data/(synthetic_scene_\d+)/viewpoints/([^/]+)/([^/]+)$')
STRUCTURED3D_EXCLUDED_TYPES = {'door', 'window', 'outwall'}


#----------------------------------------------------------------------------
# 분할 ZIP 읽기

class SplitFile(io.RawIOBase):
    """바이트 단위로 쪼개진 파일(.zip.001, .zip.002, ...)을 하나의 파일처럼 읽습니다."""

    def __init__(self, paths):
        super().__init__()
        self.paths = list(paths)
        self.sizes = [os.path.getsize(p) for p in self.paths]
        self.total = sum(self.sizes)
        self.pos = 0
        self.handles = {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.total + offset}[whence]
        return self.pos

    @staticmethod
    def _read_part(handle, offset, size, retries=8):
        """WSL의 /mnt 읽기는 메모리가 부족하면 ENOMEM으로 실패합니다. 크기를 줄여 기다렸다가 다시 읽습니다."""
        for attempt in range(retries):
            try:
                handle.seek(offset)
                return handle.read(size)
            except OSError as error:
                if error.errno != errno.ENOMEM or attempt == retries - 1:
                    raise
                size = max(size // 2, min(size, 1 << 16))
                time.sleep(2 ** attempt)

    def readinto(self, buffer):
        wanted = len(buffer)
        got = 0
        start = 0
        for path, size in zip(self.paths, self.sizes):
            if got >= wanted:
                break
            if self.pos < start + size:
                handle = self.handles.get(path)
                if handle is None:
                    handle = self.handles[path] = open(path, 'rb')
                count = min(wanted - got, start + size - self.pos)
                data = self._read_part(handle, self.pos - start, count)
                buffer[got:got + len(data)] = data
                got += len(data)
                self.pos += len(data)
                if len(data) < count:
                    break  # 짧게 읽었으면 다음 파트로 넘어가지 않습니다. BufferedReader가 이어서 읽습니다.
            start += size
        return got

    def close(self):
        for handle in self.handles.values():
            handle.close()
        self.handles = {}
        super().close()


def open_split_zip(zip_glob: str) -> zipfile.ZipFile:
    parts = sorted(glob.glob(zip_glob))
    if not parts:
        raise click.ClickException(f'ZIP 파트를 찾을 수 없습니다: {zip_glob}')
    return zipfile.ZipFile(io.BufferedReader(SplitFile(parts), buffer_size=1 << 20))


class RealseeIndex:
    """
    ZIP 목록을 시점별 오프셋 배열로 줄인 색인입니다.

    zipfile의 목록은 Realsee3D(항목 167만 개)에서 1.6GB를 차지해 WSL 메모리가 부족해지므로,
    필요한 파일의 위치만 남기고 직접 읽습니다.
    """
    FILES = ('depth_image.png', 'depth_scale.txt', 'extrinsics.txt', 'floor.txt')

    def __init__(self, zip_glob: str, files: tuple = FILES):
        archive = open_split_zip(zip_glob)
        self.files = tuple(files)
        self._fp = archive.fp
        self.scenes = {}
        rows = {}
        for info in archive.infolist():
            match = REALSEE_FILE_RE.match(info.filename)
            if match and match.group(3) in self.files:
                rows.setdefault((match.group(1), match.group(2)), {})[match.group(3)] = (info.header_offset, info.compress_size, info.compress_type)
        self._entries = np.zeros((len(rows), len(self.files), 3), dtype=np.int64)
        for row, ((scene, vp), found) in enumerate(rows.items()):
            self.scenes.setdefault(scene, []).append((vp, row))
            for column, name in enumerate(self.files):
                self._entries[row, column] = found[name]
        archive.filelist = []
        archive.NameToInfo = {}

    def read(self, row: int, name: str) -> bytes:
        offset, compress_size, method = (int(v) for v in self._entries[row, self.files.index(name)])
        self._fp.seek(offset)
        header = self._fp.read(30)
        name_length, extra_length = struct.unpack('<HH', header[26:30])
        self._fp.seek(offset + 30 + name_length + extra_length)
        data = self._fp.read(compress_size)
        return zlib.decompress(data, -15) if method == zipfile.ZIP_DEFLATED else data


#----------------------------------------------------------------------------
# Realsee3D 선별: depth 기반 FPS

def depth_descriptor(png_bytes: bytes, depth_scale: float) -> np.ndarray:
    """
    깊이 파노라마를 씬 안 시점 비교용 기술자로 바꿉니다.

    log(d+0.1) (m)을 64×32로 줄이고 sqrt(cos(lat))로 가중합니다.
    두 기술자의 L2 거리는 구면 평균 로그 깊이 차이(RMS)입니다.
    """
    depth = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32) / depth_scale
    present = depth > 0
    depth = np.where(present, depth, np.median(depth[present]) if present.any() else 1.0)
    small = cv2.resize(np.log(depth + 0.1), (64, 32), interpolation=cv2.INTER_AREA)
    lat_weight = np.sqrt(np.sin((np.arange(32) + 0.5) / 32 * np.pi))[:, None]
    return (small * lat_weight).ravel() / math.sqrt((lat_weight ** 2).sum() * 64)


def farthest_point_sampling(descriptors: np.ndarray, count: int):
    """
    시드는 평균에 가장 가까운 시점이고, 이후 기존 선택에서 가장 먼 시점을 차례로 고릅니다.

    Returns:
        order: 선택 순서의 인덱스 목록
        radius: 선택 당시 최소 거리 (첫 점은 inf)
    """
    seed = int(np.argmin(np.linalg.norm(descriptors - descriptors.mean(axis=0), axis=1)))
    order = [seed]
    radius = [float('inf')]
    distance = np.linalg.norm(descriptors - descriptors[seed], axis=1)
    for _ in range(min(count, len(descriptors)) - 1):
        index = int(np.argmax(distance))
        order.append(index)
        radius.append(float(distance[index]))
        distance = np.minimum(distance, np.linalg.norm(descriptors - descriptors[index], axis=1))
    return order, radius


def merge_realsee_rows(scene_rows: list, target: int) -> list:
    """씬별 상위 후보를 모아 반경 내림차순으로 target개를 고릅니다. 각 씬의 시드(반경 inf)가 먼저 들어갑니다."""
    rows = sorted((row for rows in scene_rows for row in rows), key=lambda row: (-row['radius'], row['stem']))
    return sorted(rows[:target], key=lambda row: row['stem'])


def _read_realsee_scene(index: RealseeIndex, scene: str, per_scene_cap: int) -> list:
    viewpoints = sorted(index.scenes[scene], key=lambda item: (len(item[0]), item[0]))
    descriptors = np.stack([depth_descriptor(index.read(row, 'depth_image.png'), float(index.read(row, 'depth_scale.txt'))) for _, row in viewpoints])
    order, radius = farthest_point_sampling(descriptors, per_scene_cap)
    rows = []
    for rank, (position, r) in enumerate(zip(order, radius)):
        vp, row = viewpoints[position]
        extrinsics = np.loadtxt(io.BytesIO(index.read(row, 'extrinsics.txt')))
        rows.append(dict(stem=f'{scene}__{vp}', scene=scene, vp=vp, floor=index.read(row, 'floor.txt').decode().strip(),
                         rank=rank, radius=r, cam_x=float(extrinsics[0, 3]), cam_y=float(extrinsics[1, 3]), cam_z=float(extrinsics[2, 3])))
    return rows


def select_realsee_from_zip(zip_glob: str, out: str, target: int = 25000, per_scene_cap: int = 6, max_scenes: int = None) -> list:
    """실사를 제외한 synthetic_data에서 depth 기반 FPS로 시점을 선별합니다. 씬 단위로 이어서 실행할 수 있습니다."""
    index = RealseeIndex(zip_glob)
    names = sorted(index.scenes)
    if max_scenes is not None:
        names = names[::max(1, len(names) // max_scenes)][:max_scenes]
    print(f'씬 {len(names)}개, 시점 {sum(len(index.scenes[n]) for n in names)}개')

    partial = out + '.partial.jsonl'
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    scene_rows = {}
    if os.path.isfile(partial):
        with open(partial, 'rt') as f:
            for line in f:
                rows = json.loads(line)
                scene_rows[rows[0]['scene']] = rows
    with open(partial, 'at') as f:
        for scene in tqdm(names, desc='FPS', mininterval=30):
            if scene in scene_rows:
                continue
            rows = _read_realsee_scene(index, scene, per_scene_cap)
            scene_rows[scene] = rows
            f.write(json.dumps(rows) + '\n')
            f.flush()

    selected = merge_realsee_rows([scene_rows[n] for n in names], target)
    with open(out, 'wt', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['stem', 'scene', 'vp', 'floor', 'rank', 'radius', 'cam_x', 'cam_y', 'cam_z'])
        writer.writeheader()
        writer.writerows(selected)
    finite = [row['radius'] for row in selected if math.isfinite(row['radius'])]
    counts = np.bincount(np.bincount(np.unique([row['scene'] for row in selected], return_inverse=True)[1]))
    print(f'선택 {len(selected)}개, 최소 반경 {min(finite) if finite else float("inf"):.3f}, 씬별 선택 수 분포 {dict(enumerate(counts.tolist()))}')
    return selected


def extract_realsee_from_zip(selection: str, zip_glob: str, out: str) -> int:
    """선별한 시점의 JPG를 <out>/<stem>.jpg로 추출합니다. 이미 있으면 건너뜁니다."""
    index = RealseeIndex(zip_glob, files=('panoImage_1600.jpg',))
    positions = {(scene, vp): position for scene, viewpoints in index.scenes.items() for vp, position in viewpoints}
    os.makedirs(out, exist_ok=True)
    with open(selection, 'rt', newline='') as f:
        rows = list(csv.DictReader(f))
    written = 0
    for row in tqdm(rows, desc='extract'):
        target = os.path.join(out, row['stem'] + '.jpg')
        if os.path.exists(target):
            continue
        data = index.read(positions[(row['scene'], row['vp'])], 'panoImage_1600.jpg')
        with open(target + '.tmp', 'wb') as f:
            f.write(data)
        os.replace(target + '.tmp', target)
        written += 1
    print(f'추출 {written}개, 전체 {len(rows)}개')
    return written


#----------------------------------------------------------------------------
# Structured3D 선별: 방 유형 균등 샘플링

def scan_structured3d(root: str, config: str = 'full', lighting: str = 'rawlight', scene_limit: int = None):
    """
    Returns:
        items: (stem, scene, room, type, relpath) 목록
        mapped: 방 유형을 찾은 파노라마 수
        total: 전체 파노라마 수
    """
    items = []
    mapped = 0
    total = 0
    scene_dirs = sorted(p for p in Path(root).iterdir() if p.is_dir() and p.name.startswith('scene_'))
    for scene_dir in scene_dirs[:scene_limit]:
        with open(scene_dir / 'annotation_3d.json', 'rt') as f:
            types = {str(item['ID']): item['type'] for item in json.load(f).get('semantics', [])}
        rendering = scene_dir / '2D_rendering'
        if not rendering.is_dir():
            continue
        for room_dir in sorted(p for p in rendering.iterdir() if p.is_dir()):
            image = room_dir / 'panorama' / config / f'rgb_{lighting}.png'
            if not image.is_file():
                continue
            total += 1
            room_type = types.get(room_dir.name)
            if room_type is None:
                continue
            mapped += 1
            if room_type in STRUCTURED3D_EXCLUDED_TYPES:
                continue
            items.append((f'{scene_dir.name}__{room_dir.name}', scene_dir.name, room_dir.name, room_type, str(image.relative_to(root))))
    return items, mapped, total


def water_fill(counts: dict, target: int) -> dict:
    """유형별 할당량을 Σ min(n, q) = target이 되도록 정합니다. 적은 유형은 전부 쓰고 나머지를 고르게 나눕니다."""
    remaining = min(target, sum(counts.values()))
    quota = {key: 0 for key in counts}
    open_keys = sorted(counts, key=lambda k: counts[k])
    while remaining > 0 and open_keys:
        share = max(1, remaining // len(open_keys))
        for key in list(open_keys):
            take = min(share, counts[key] - quota[key], remaining)
            quota[key] += take
            remaining -= take
            if quota[key] >= counts[key]:
                open_keys.remove(key)
            if remaining == 0:
                break
    return quota


def select_structured3d_items(items: list, target: int, seed: int = 0) -> list:
    """방 유형 균등 샘플링. 유형 안에서는 씬을 돌아가며 뽑아 한 씬에 몰리지 않게 합니다."""
    by_type = {}
    for item in items:
        by_type.setdefault(item[3], {}).setdefault(item[1], []).append(item)
    quota = water_fill({t: sum(len(v) for v in scenes.values()) for t, scenes in by_type.items()}, target)
    rng = np.random.default_rng(seed)
    selected = []
    for room_type in sorted(by_type):
        scenes = by_type[room_type]
        scene_names = sorted(scenes)
        rng.shuffle(scene_names)
        queues = [list(scenes[name]) for name in scene_names]
        for queue in queues:
            rng.shuffle(queue)
        taken = 0
        depth = 0
        while taken < quota[room_type]:
            for queue in queues:
                if depth < len(queue) and taken < quota[room_type]:
                    selected.append(tuple(queue[depth]))
                    taken += 1
            depth += 1
    return sorted(selected)


#----------------------------------------------------------------------------
# ingest: 변환 결과 검증과 manifest 생성

def luminance_of(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array(LUMA_REC709, dtype=np.float32)


def image_stats(rgb: np.ndarray) -> dict:
    """게인을 나중에 정해도 구간 비율을 계산할 수 있도록 로그 휘도 히스토그램을 남깁니다."""
    lum = luminance_of(rgb)
    present = lum > PRESENT_THRESHOLD
    values = lum[present]
    hist = np.histogram(np.log10(values), bins=HIST_EDGES)[0] if values.size else np.zeros(len(HIST_EDGES) - 1, dtype=np.int64)
    return dict(median=float(np.median(values)) if values.size else 0.0, max=float(values.max()) if values.size else 0.0,
                num_pixels=int(lum.size), hist=hist.tolist())


def fraction_above(stats: dict, threshold: float) -> float:
    """히스토그램에서 threshold 이상인 픽셀 비율을 구합니다 (bin 안은 선형 보간)."""
    hist = np.asarray(stats['hist'], dtype=np.float64)
    log_t = math.log10(max(threshold, 1e-12))
    left, right = HIST_EDGES[:-1], HIST_EDGES[1:]
    portion = np.clip((right - log_t) / (right - left), 0, 1)
    return float((hist * portion).sum() / max(stats['num_pixels'], 1))


def quantile_of(stats: dict, q: float) -> float:
    hist = np.asarray(stats['hist'], dtype=np.float64)
    if hist.sum() == 0:
        return 0.0
    cum = np.cumsum(hist) / hist.sum()
    index = int(np.searchsorted(cum, q))
    return float(10 ** HIST_EDGES[min(index + 1, len(HIST_EDGES) - 1)])


def seam_ratio(lum: np.ndarray) -> float:
    """ERP 좌우 경계의 차이를 일반 인접 열 차이와 비교합니다. 이어지는 파노라마면 1 근처입니다."""
    log_lum = np.log(lum + 1e-3)
    seam = np.median(np.abs(log_lum[:, 0] - log_lum[:, -1]))
    inner = np.median(np.abs(np.diff(log_lum, axis=1)))
    return float((seam + 0.01) / (inner + 0.01))


def has_floor_hole(lum: np.ndarray) -> bool:
    """파노라마 아래쪽이 비어 있으면(값 0) True입니다."""
    bottom = lum[int(lum.shape[0] * 0.9):]
    return bool((bottom <= PRESENT_THRESHOLD).mean() > 0.5)


def laval_reference(laval_root: str, laval_split: str, cache_path: str = None) -> dict:
    """Laval train에서 앵커와 구간 비율 기준값을 계산합니다."""
    if cache_path and os.path.isfile(cache_path):
        with open(cache_path, 'rt') as f:
            return json.load(f)
    with open(laval_split, 'rt') as f:
        names = json.load(f)['train']
    medians, frac300, frac1000, p999 = [], [], [], []
    for name in tqdm(names, desc='Laval reference'):
        stats = image_stats(ezexr.imread(os.path.join(laval_root, name))[..., :3])
        medians.append(stats['median'])
        frac300.append(fraction_above(stats, 300.0))
        frac1000.append(fraction_above(stats, 1000.0))
        p999.append(quantile_of(stats, 0.999))
    reference = dict(anchor=float(np.median(medians)), num_images=len(names), median_p10=float(np.percentile(medians, 10)),
                     median_p90=float(np.percentile(medians, 90)), frac300=float(np.median(frac300)), frac1000=float(np.median(frac1000)),
                     p999=float(np.median(p999)))
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        with open(cache_path, 'wt') as f:
            json.dump(reference, f, indent=1)
    return reference


def _load_cache(path: str) -> dict:
    cache = {}
    if os.path.isfile(path):
        with open(path, 'rt') as f:
            for line in f:
                row = json.loads(line)
                cache[row['relpath']] = row
    return cache


def _ingest_file(path: Path, source: str, out_root: str, res: int):
    """파일 하나를 검증하고 512×1024로 저장합니다. 거부 사유가 있으면 (None, 사유)를 반환합니다."""
    try:
        data = ezexr.imread(str(path))
    except Exception as err:
        return None, f'읽기 실패 또는 RGB 채널 없음: {err}'
    if data.ndim != 3 or data.shape[2] < 3:
        return None, f'RGB 채널이 없습니다: {data.shape}'
    rgb = data[..., :3].astype(np.float32)
    height, width = rgb.shape[:2]
    if width != 2 * height:
        return None, f'2:1 비율이 아닙니다: {height}x{width}'
    if height < res:
        return None, f'높이가 {res}보다 작습니다: {height}'
    if not np.isfinite(rgb).all():
        return None, '비유한값이 있습니다'
    if (rgb < 0).any(axis=2).mean() > 0.001:
        return None, f'음수 픽셀이 0.1%를 넘습니다: {(rgb < 0).any(axis=2).mean():.4f}'
    rgb = np.maximum(rgb, 0.0)
    if rgb.max() <= PRESENT_THRESHOLD:
        return None, '전부 검정입니다'
    if height != res:
        rgb = log_domain_resize(rgb, res, 2 * res).astype(np.float32)

    relpath = f'{source}/{path.stem}.exr'
    target = os.path.join(out_root, relpath)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    ezexr.imwrite(target, rgb, pixeltype='FLOAT', compression='PIZ')

    lum = luminance_of(rgb)
    row = image_stats(rgb)
    row.update(relpath=relpath, source=source, stem=path.stem, seam=seam_ratio(lum), floor_hole=has_floor_hole(lum))
    return row, None


def compute_gains(rows: list, anchor: float) -> dict:
    """pseudo-HDR은 소스당 상수 게인, 실사는 이미지별 게인입니다."""
    gains = {}
    for source in PSEUDO_SOURCES:
        medians = [row['median'] for row in rows if row['source'] == source and row['median'] > 0]
        if medians:
            gain = anchor / float(np.median(medians))
            for row in rows:
                if row['source'] == source:
                    gains[row['relpath']] = gain
    for row in rows:
        if row['source'] == 'real':
            gains[row['relpath']] = anchor / row['median']
    return gains


def _gamma_slope(rows: list, raw_ldr_root: str, source: str, out_root: str, max_images: int = 50):
    """중간조에서 log(HDR) 대 log(선형화한 LDR)의 기울기. 선형 출력이면 1, 감마 인코딩이면 0.45 근처입니다."""
    slopes = []
    for row in [r for r in rows if r['source'] == source][:max_images]:
        candidates = [os.path.join(raw_ldr_root, source, row['stem'] + ext) for ext in ('.jpg', '.png')]
        ldr_path = next((p for p in candidates if os.path.isfile(p)), None)
        if ldr_path is None:
            continue
        hdr = luminance_of(ezexr.imread(os.path.join(out_root, row['relpath']))[..., :3])
        ldr = cv2.imread(ldr_path, cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32) / 255.0
        ldr = cv2.resize(ldr, (hdr.shape[1], hdr.shape[0]), interpolation=cv2.INTER_AREA)
        linear = np.where(ldr <= 0.04045, ldr / 12.92, ((ldr + 0.055) / 1.055) ** 2.4)
        y = luminance_of(linear)
        mask = (y > 0.05) & (y < 0.6) & (hdr > PRESENT_THRESHOLD)
        if mask.sum() > 100:
            slopes.append(float(np.polyfit(np.log(y[mask]), np.log(hdr[mask]), 1)[0]))
    return float(np.median(slopes)) if slopes else None


def evaluate_gates(rows: list, gains: dict, reference: dict, selections: dict, raw_stems: dict, conversion: dict,
                   pilot: bool, slopes: dict) -> tuple:
    """
    소스 게이트를 평가합니다. 실패하면 사용자가 내용을 보고 판단해야 합니다 (--force로 통과).

    Returns:
        gates: 실패 메시지 목록
        table: 소스별 요약
    """
    gates = []
    table = {}
    for source in ALL_SOURCES:
        source_rows = [row for row in rows if row['source'] == source]
        if not source_rows:
            continue
        adjusted300 = [fraction_above(row, 300.0 / gains[row['relpath']]) for row in source_rows]
        adjusted1000 = [fraction_above(row, 1000.0 / gains[row['relpath']]) for row in source_rows]
        seam_bad = float(np.mean([row['seam'] > 3.0 for row in source_rows]))
        hole = float(np.mean([row['floor_hole'] for row in source_rows]))
        medians = [row['median'] * gains[row['relpath']] for row in source_rows]
        summary = dict(count=len(source_rows), median_p10=float(np.percentile(medians, 10)), median_p50=float(np.median(medians)), median_p90=float(np.percentile(medians, 90)),
                       frac300=float(np.median(adjusted300)), frac1000=float(np.median(adjusted1000)), seam_bad=seam_bad, floor_hole=hole, gamma_slope=slopes.get(source))
        if source != 'real':
            summary['gain'] = gains[source_rows[0]['relpath']]
        table[source] = summary

        if seam_bad > 0.05:
            gates.append(f'{source}: 이음새 불연속 이미지가 {seam_bad:.1%}입니다')
        if hole > 0.05:
            gates.append(f'{source}: 바닥 결손 이미지가 {hole:.1%}입니다')
        if source in PSEUDO_SOURCES:
            if source not in conversion:
                gates.append(f'{source}: conversion.json에 변환 정보가 없습니다')
            if summary['frac300'] < 0.1 * reference['frac300']:
                gates.append(f"{source}: 300 cd/m² 이상 비율 {summary['frac300']:.5f}이 Laval {reference['frac300']:.5f}의 10% 미만입니다")
            if summary['frac1000'] < 0.1 * reference['frac1000']:
                gates.append(f"{source}: 1000 cd/m² 이상 비율 {summary['frac1000']:.5f}이 Laval {reference['frac1000']:.5f}의 10% 미만입니다")
            slope = slopes.get(source)
            if slope is not None and abs(slope - 1.0) > 0.15:
                gates.append(f'{source}: 중간조 log-log 기울기가 {slope:.2f}입니다 (0.45 근처면 감마 인코딩 의심)')
            selected = selections.get(source)
            if selected is not None:
                stems = raw_stems[source]
                extra = stems - selected
                missing = selected - stems
                if extra:
                    gates.append(f'{source}: 선별에 없는 파일 {len(extra)}개 (예: {sorted(extra)[:3]})')
                if missing and not pilot:
                    gates.append(f'{source}: 선별했지만 없는 파일 {len(missing)}개 (예: {sorted(missing)[:3]})')
    return gates, table


def write_contact_sheet(rows: list, gains: dict, out_root: str, source: str, columns: int = 6, tiles: int = 24) -> None:
    from training.tonemapping import hdr_to_uint8
    import torch
    source_rows = [row for row in rows if row['source'] == source]
    if not source_rows:
        return
    picks = source_rows[::max(1, len(source_rows) // tiles)][:tiles]
    images = []
    for row in picks:
        rgb = ezexr.imread(os.path.join(out_root, row['relpath']))[..., :3] * gains[row['relpath']]
        rgb = cv2.resize(rgb.astype(np.float32), (256, 128), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)[None].copy())
        images.append(hdr_to_uint8(tensor)[0].numpy().transpose(1, 2, 0))
    while len(images) % columns != 0:
        images.append(np.zeros_like(images[0]))
    grid = np.concatenate([np.concatenate(images[i:i + columns], axis=1) for i in range(0, len(images), columns)], axis=0)
    cv2.imwrite(os.path.join(out_root, f'contact_{source}.png'), grid[..., ::-1])


def ingest_dataset(raw_root: str, selection_dir: str, laval_root: str, laval_split: str, out_root: str,
                   res: int = 512, pilot: int = None, ldr_root: str = None, force: bool = False, seed: int = 0):
    """
    Returns:
        dict(gates, table, reference, rejected, manifest): manifest는 게이트 통과 또는 force일 때 경로이고, 아니면 None
    """
    os.makedirs(out_root, exist_ok=True)
    reference = laval_reference(laval_root, laval_split, os.path.join(out_root, 'laval_reference.json'))
    print(f"앵커(Laval train 이미지별 휘도 중앙값의 중앙값): {reference['anchor']:.3f} cd/m²")

    conversion = {}
    conversion_path = os.path.join(raw_root, 'conversion.json')
    if os.path.isfile(conversion_path):
        with open(conversion_path, 'rt') as f:
            conversion = json.load(f)

    selections = {}
    for source in PSEUDO_SOURCES:
        selection_path = os.path.join(selection_dir, f'{source}.csv') if selection_dir else None
        if selection_path and os.path.isfile(selection_path):
            with open(selection_path, 'rt', newline='') as f:
                selections[source] = {row['stem'] for row in csv.DictReader(f)}

    rng = np.random.default_rng(seed)
    cache_path = os.path.join(out_root, 'ingest_cache.jsonl')
    cache = _load_cache(cache_path)
    rows = []
    rejected = []
    raw_stems = {}
    with open(cache_path, 'at') as cache_file:
        for source in ALL_SOURCES:
            source_dir = Path(raw_root) / source
            files = sorted(p for p in source_dir.glob('*') if p.suffix.lower() == '.exr') if source_dir.is_dir() else []
            raw_stems[source] = {p.stem for p in files}
            if pilot is not None and len(files) > pilot:
                files = [files[i] for i in sorted(rng.choice(len(files), size=pilot, replace=False))]
            for path in tqdm(files, desc=f'ingest {source}'):
                relpath = f'{source}/{path.stem}.exr'
                if relpath in cache and os.path.isfile(os.path.join(out_root, relpath)):
                    rows.append(cache[relpath])
                    continue
                row, reason = _ingest_file(path, source, out_root, res)
                if row is None:
                    rejected.append(dict(file=str(path), reason=reason))
                    continue
                rows.append(row)
                cache_file.write(json.dumps(row) + '\n')
                cache_file.flush()
    if not rows:
        raise click.ClickException(f'{raw_root}에서 쓸 수 있는 파일을 찾지 못했습니다')

    gains = compute_gains(rows, reference['anchor'])
    slopes = {}
    if ldr_root:
        for source in PSEUDO_SOURCES:
            slopes[source] = _gamma_slope(rows, ldr_root, source, out_root)
    gates, table = evaluate_gates(rows, gains, reference, selections, raw_stems, conversion, pilot is not None, slopes)

    for source in ALL_SOURCES:
        write_contact_sheet(rows, gains, out_root, source)

    stats = dict(reference=reference, table=table, gates=gates, rejected=rejected, conversion=conversion, pilot=pilot, res=res)
    with open(os.path.join(out_root, 'stats.json'), 'wt') as f:
        json.dump(stats, f, indent=1, ensure_ascii=False)

    print('\n소스별 요약 (게인 적용 후, Laval train과 비교):')
    print(f"  Laval: 휘도 중앙값 {reference['anchor']:.2f}, ≥300 {reference['frac300']:.5f}, ≥1000 {reference['frac1000']:.5f}")
    for source, summary in table.items():
        print(f"  {source}: {summary['count']}장, 휘도 중앙값 p10/p50/p90 {summary['median_p10']:.2f}/{summary['median_p50']:.2f}/{summary['median_p90']:.2f}, ≥300 {summary['frac300']:.5f}, ≥1000 {summary['frac1000']:.5f}")
    if rejected:
        print(f'거부된 파일 {len(rejected)}개 (stats.json 참고). 예: {rejected[0]}')

    manifest_path = os.path.join(out_root, 'manifest.csv')
    if gates and not force:
        print('\n게이트 실패. 내용을 확인한 뒤 해결하거나 --force로 통과하세요:')
        for gate in gates:
            print(f'  - {gate}')
        if os.path.isfile(manifest_path):
            os.remove(manifest_path)
        return dict(gates=gates, table=table, reference=reference, rejected=rejected, manifest=None)

    with open(manifest_path, 'wt', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['relpath', 'source', 'gain', 'median', 'p99', 'p999', 'max', 'frac300', 'frac1000'])
        writer.writeheader()
        for row in rows:
            gain = gains[row['relpath']]
            writer.writerow(dict(relpath=row['relpath'], source=row['source'], gain=gain, median=row['median'], p99=quantile_of(row, 0.99), p999=quantile_of(row, 0.999),
                                 max=row['max'], frac300=fraction_above(row, 300.0 / gain), frac1000=fraction_above(row, 1000.0 / gain)))
    print(f'\nmanifest: {manifest_path} ({len(rows)}장)')
    return dict(gates=gates, table=table, reference=reference, rejected=rejected, manifest=manifest_path)


#----------------------------------------------------------------------------

@click.group()
def cli():
    """Stage 1 혼합 데이터 준비 도구"""


@cli.command('select-realsee')
@click.option('--zip_glob', required=True, help='분할 ZIP 파트 경로 패턴')
@click.option('--target', type=int, default=25000, help='선택 수 [기본값: 25000]')
@click.option('--per_scene_cap', type=int, default=6, help='씬당 후보 수 [기본값: 6]')
@click.option('--max_scenes', type=int, default=None, help='파일럿용 씬 수')
@click.option('--out', required=True, help='출력 CSV')
def select_realsee_command(zip_glob, target, per_scene_cap, max_scenes, out):
    """depth 기반 FPS로 Realsee3D 합성 시점을 선별합니다. 중단해도 이어서 실행됩니다."""
    select_realsee_from_zip(zip_glob, out, target=target, per_scene_cap=per_scene_cap, max_scenes=max_scenes)


@cli.command('extract-realsee')
@click.option('--selection', required=True, help='select-realsee 출력 CSV')
@click.option('--zip_glob', required=True, help='분할 ZIP 파트 경로 패턴')
@click.option('--out', required=True, help='JPG 출력 디렉토리')
def extract_realsee_command(selection, zip_glob, out):
    """선별한 Realsee3D JPG를 추출합니다."""
    extract_realsee_from_zip(selection, zip_glob, out)


@cli.command('select-structured3d')
@click.option('--root', required=True, help='Structured3D 루트')
@click.option('--target', type=int, default=12000, help='선택 수 [기본값: 12000]')
@click.option('--config', default='full', help='렌더링 구성 [기본값: full]')
@click.option('--lighting', default='rawlight', help='조명 [기본값: rawlight]')
@click.option('--check', is_flag=True, help='첫 10씬의 매핑률과 유형 분포만 출력')
@click.option('--force', is_flag=True, help='매핑률이 낮아도 계속')
@click.option('--seed', type=int, default=0)
@click.option('--out', default=None, help='출력 CSV')
def select_structured3d_command(root, target, config, lighting, check, force, seed, out):
    """방 유형 균등 샘플링으로 Structured3D 파노라마를 선별합니다."""
    items, mapped, total = scan_structured3d(root, config, lighting, scene_limit=10)
    rate = mapped / max(total, 1)
    print(f'첫 10씬 매핑률: {mapped}/{total} = {rate:.3f}')
    if check:
        types = {}
        for item in items:
            types[item[3]] = types.get(item[3], 0) + 1
        print(dict(sorted(types.items())))
        return
    if rate < 0.95 and not force:
        raise click.ClickException('매핑률이 95% 미만입니다. 데이터 구조를 확인하세요 (--force로 통과).')
    if out is None:
        raise click.UsageError('--out이 필요합니다')
    items, mapped, total = scan_structured3d(root, config, lighting)
    selected = select_structured3d_items(items, target, seed=seed)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'wt', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['stem', 'scene', 'room', 'type', 'relpath'])
        writer.writerows(selected)
    types = {}
    for item in selected:
        types[item[3]] = types.get(item[3], 0) + 1
    print(f'전체 {total}개 중 {len(selected)}개 선택. 유형별: {dict(sorted(types.items()))}')


@cli.command('ingest')
@click.option('--raw_root', required=True, help='변환 결과 루트 (raw/)')
@click.option('--selection_dir', default=None, help='선별 CSV 디렉토리')
@click.option('--laval_root', required=True, help='Laval 512×1024 디렉토리')
@click.option('--laval_split', required=True, help='Laval 분할 JSON')
@click.option('--out_root', required=True, help='출력 루트')
@click.option('--res', type=int, default=512, help='출력 높이 [기본값: 512]')
@click.option('--pilot', type=int, default=None, help='소스별 N장만 처리')
@click.option('--ldr_root', default=None, help='원본 LDR 루트 (감마 인코딩 검사용)')
@click.option('--force', is_flag=True, help='게이트 실패에도 manifest를 만든다')
def ingest_command(raw_root, selection_dir, laval_root, laval_split, out_root, res, pilot, ldr_root, force):
    """변환 결과를 검증하고 학습용 데이터와 manifest.csv를 만듭니다."""
    result = ingest_dataset(raw_root, selection_dir, laval_root, laval_split, out_root, res=res, pilot=pilot, ldr_root=ldr_root, force=force)
    if result['manifest'] is None:
        sys.exit(1)


if __name__ == '__main__':
    cli()
