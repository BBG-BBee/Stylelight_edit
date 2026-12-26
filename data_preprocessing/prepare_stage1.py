"""
Stage 1 혼합 데이터 준비 도구

작업 순서:
    1. select-realsee, select-structured3d: 후보 선별 (candidates/ CSV)
    2. extract-realsee: 후보 Realsee3D JPG 추출
    3. select-highlight: 후보 중 위쪽에 포화된 광원이 보이는 이미지만 남겨 변환 대상 CSV 생성
    4. 사용자가 LDR을 pseudo-HDR로 변환해 raw/ 아래에 둔다
    5. ingest: 검증, 512×1024 리사이즈, 스케일 산출, manifest.csv 생성

사용자 입력 규격 (raw/):
    raw/structured3d/<scene>__<room>.exr
    raw/realsee/<scene>__<vp>.exr
    raw/real/train/<이름>.exr, raw/real/val/<이름>.exr   # 하위 폴더 없이 두면 전부 학습용
    raw/conversion.json   # 소스별 모델, 커밋, 가중치 sha256, 입력 해상도, 입력 인코딩
    선형 RGB(감마 없음), 2:1 비율, 높이 512 이상, 임의 게인 없음 (1.0이 LDR의 흰색)

사용법:
    python prepare_stage1.py select-realsee --zip_glob '<dir>/synthetic_scene_pack.zip.*' --out selection/candidates/realsee.csv
    python prepare_stage1.py extract-realsee --selection selection/candidates/realsee.csv --zip_glob '<...>' --out ldr/realsee
    python prepare_stage1.py select-structured3d --root <S3D> --out selection/candidates/structured3d.csv \
        --corrupted_list data_splits/selection/structured3d_corrupted.json
    python prepare_stage1.py select-highlight --candidates selection/candidates/realsee.csv --ldr_root ldr/realsee --out selection/realsee.csv
    python prepare_stage1.py select-highlight --candidates selection/candidates/structured3d.csv --ldr_root <S3D> --out selection/structured3d.csv
    python prepare_stage1.py ingest --raw_root raw --selection_dir selection --laval_root <laval> \
        --laval_split data_splits/laval_split.json --out_root stage1_root --pilot 100 --ldr_root ldr --structured3d_root <S3D>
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')

import click
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from skylibs import ezexr
from utils.hdr_utils import log_domain_resize, LUMA_REC709

PSEUDO_SOURCES = ('structured3d', 'realsee')
REAL_VAL = 'real_val'                       # 학습에서 뺀 실사 검증용. manifest_val.csv에만 들어간다
REAL_SOURCES = ('real', REAL_VAL)
ALL_SOURCES = PSEUDO_SOURCES + REAL_SOURCES
PRESENT_THRESHOLD = 1e-6
HIST_EDGES = np.linspace(-5.0, 7.0, 193)    # log10(Y), 1/16 decade
REALSEE_FILE_RE = re.compile(r'^synthetic_data/(synthetic_scene_\d+)/viewpoints/([^/]+)/([^/]+)$')
STRUCTURED3D_ROOM_TYPES = ('living room', 'bedroom', 'kitchen', 'bathroom')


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
# Structured3D 선별: 집마다 방 유형별 대표 1장

def load_corrupted_list(path: str) -> set:
    """손상 이미지 경로의 JSON 배열을 읽어 Structured3D 루트 기준 상대 경로(scene_...)로 맞춥니다."""
    with open(path, 'rt') as f:
        return {entry[entry.index('scene_'):] for entry in json.load(f)}


def is_readable_png(path: str) -> bool:
    """CRC까지 확인하며 끝까지 디코딩되는지 검사합니다."""
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
    except Exception:
        return False
    return True


def scan_structured3d(root: str, config: str = 'full', lighting: str = 'rawlight', scene_limit: int = None,
                      room_types: tuple = STRUCTURED3D_ROOM_TYPES, corrupted: set = frozenset()):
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
            relpath = image.relative_to(root).as_posix()
            if room_type not in room_types or relpath in corrupted:
                continue
            items.append((f'{scene_dir.name}__{room_dir.name}', scene_dir.name, room_dir.name, room_type, relpath))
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


def select_structured3d_items(items: list, target: int, seed: int = 0, is_valid=None) -> list:
    """
    집(scene)마다 방 유형별 대표를 1장씩 고릅니다.

    같은 유형의 방이 여럿이면 임의로 고르고, is_valid(item)이 거짓이면 같은 집의 다른 방으로 바꿉니다.
    대표가 target보다 많으면 유형이 고르게 남도록 줄입니다. 적으면 있는 만큼만 돌려줍니다.
    """
    rng = np.random.default_rng(seed)
    groups = {}
    for item in sorted(items):
        groups.setdefault((item[3], item[1]), []).append(item)
    by_type = {}
    for (room_type, _scene), candidates in tqdm(sorted(groups.items()), desc='structured3d', disable=is_valid is None):
        for i in rng.permutation(len(candidates)):
            if is_valid is None or is_valid(candidates[i]):
                by_type.setdefault(room_type, []).append(tuple(candidates[i]))
                break
    quota = water_fill({room_type: len(group) for room_type, group in by_type.items()}, target)
    selected = []
    for room_type, group in sorted(by_type.items()):
        selected += [group[i] for i in rng.permutation(len(group))[:quota[room_type]]]
    return sorted(selected)


#----------------------------------------------------------------------------
# 광원이 보이는 이미지만 남기기

SATURATED_LINEAR = 0.95     # 선형 값. sRGB 8비트로 약 249


def upper_saturation(path: str) -> float:
    """
    위쪽 반구에서 포화된 영역이 전체 구면에서 차지하는 비율 (입체각 기준).

    변환기는 포화된 곳만 고휘도로 복원하므로, 이 값이 0에 가까우면 변환해도 강한 광원이 생기지 않습니다.
    아래쪽은 흰 천이나 바닥 반사가 섞이므로 세지 않습니다. 변환 해상도인 1024×512에서 잽니다.
    """
    image = read_ldr(path).astype(np.float32)
    if image.shape[:2] != (512, 1024):
        image = cv2.resize(image, (1024, 512))
    threshold = (1.055 * SATURATED_LINEAR ** (1 / 2.4) - 0.055) * 255.0
    edges = np.cos(np.linspace(0, np.pi, 513))
    row_weight = (edges[:-1] - edges[1:]) / 2 / 1024
    return float(((image[:256].max(axis=2) >= threshold).sum(axis=1) * row_weight[:256]).sum())


def select_highlight_rows(candidates: str, ldr_root: str, min_sat: float, workers: int = 8) -> tuple:
    """
    후보 CSV에 sat_up 열을 채우고 min_sat 이상인 행만 고릅니다. sat_up이 이미 있으면 이미지를 다시 읽지 않습니다.

    Returns:
        rows: sat_up을 채운 후보 전체
        kept: 남긴 행
    """
    with open(candidates, 'rt', newline='') as f:
        rows = list(csv.DictReader(f))
    todo = [row for row in rows if not row.get('sat_up')]
    if todo:
        if not ldr_root:
            raise click.UsageError('sat_up 열이 없는 후보가 있어 --ldr_root가 필요합니다')
        paths = [os.path.join(ldr_root, row['relpath'] if 'relpath' in row else row['stem'] + '.jpg') for row in todo]
        with ThreadPoolExecutor(workers) as pool:
            for row, value in zip(todo, tqdm(pool.map(upper_saturation, paths), total=len(paths), desc='sat_up', mininterval=10)):
                row['sat_up'] = f'{value:.7f}'
    return rows, [row for row in rows if float(row['sat_up']) >= min_sat]


def write_rows(path: str, rows: list) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + '.tmp', 'wt', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(path + '.tmp', path)


#----------------------------------------------------------------------------
# ingest: 변환 결과 검증과 manifest 생성

def read_exr(path: str, retries: int = 4) -> np.ndarray:
    """
    EXR을 읽습니다. 실패하면 기다렸다가 다시 읽습니다.

    WSL의 /mnt 읽기는 메모리가 부족하면 잠깐 실패합니다. OpenEXR은 원인(errno)을 알려 주지 않으므로 OSError면 모두 다시 읽습니다.
    """
    for attempt in range(retries):
        try:
            return ezexr.imread(str(path))
        except OSError:
            if attempt == retries - 1 or not os.path.isfile(path):
                raise
            time.sleep(2 ** attempt)


def read_ldr(path: str, retries: int = 4) -> np.ndarray:
    """8비트 이미지를 BGR로 읽습니다. cv2는 실패하면 예외 없이 None을 돌려주므로, None이면 기다렸다가 다시 읽습니다."""
    for attempt in range(retries):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is not None:
            return image
        if attempt == retries - 1 or not os.path.isfile(path):
            break
        time.sleep(2 ** attempt)
    raise click.ClickException(f'이미지를 읽지 못했습니다: {path}')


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
        stats = image_stats(read_exr(os.path.join(laval_root, name))[..., :3])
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
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # 강제 종료로 잘린 줄. 그 이미지만 다시 처리한다
                cache[row['relpath']] = row
    return cache


def _raw_signature(path: Path, res: int) -> list:
    """원본 파일이나 --res가 바뀌면 달라지는 값입니다."""
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns, res]


def _is_reusable(row: dict, path: Path, res: int, out_root: str) -> bool:
    """캐시 행을 그대로 써도 되는지 봅니다. 저장된 파일의 크기도 비교해, 쓰다가 끊긴 파일은 다시 만듭니다."""
    target = os.path.join(out_root, row['relpath'])
    return row.get('raw') == _raw_signature(path, res) and os.path.isfile(target) and os.path.getsize(target) == row.get('bytes')


def _ingest_file(path: Path, source: str, out_root: str, res: int):
    """파일 하나를 검증하고 512×1024로 저장합니다. 거부 사유가 있으면 (None, 사유)를 반환합니다."""
    signature = _raw_signature(path, res)
    try:
        data = read_exr(path)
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
    row.update(relpath=relpath, source=source, stem=path.stem, seam=seam_ratio(lum), floor_hole=has_floor_hole(lum),
               raw=signature, bytes=os.path.getsize(target))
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
        if row['source'] in REAL_SOURCES:
            gains[row['relpath']] = anchor / row['median']
    return gains


def _gamma_slope(rows: list, source: str, out_root: str, raw_ldr_root: str = None, ldr_paths: dict = None, max_images: int = 50):
    """
    중간조에서 log(HDR) 대 log(선형화한 LDR)의 기울기. 선형 출력이면 1, 감마 인코딩이면 0.45 근처입니다.

    LDR은 <raw_ldr_root>/<source>/<stem>.jpg|png에서 먼저 찾고, 없으면 ldr_paths[stem]을 씁니다.
    """
    slopes = []
    for row in [r for r in rows if r['source'] == source][:max_images]:
        candidates = [os.path.join(raw_ldr_root, source, row['stem'] + ext) for ext in ('.jpg', '.png')] if raw_ldr_root else []
        if ldr_paths and row['stem'] in ldr_paths:
            candidates.append(ldr_paths[row['stem']])
        ldr_path = next((p for p in candidates if os.path.isfile(p)), None)
        if ldr_path is None:
            continue
        hdr = luminance_of(read_exr(os.path.join(out_root, row['relpath']))[..., :3])
        ldr = read_ldr(ldr_path)[..., ::-1].astype(np.float32) / 255.0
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

    Args:
        selections: 소스별 선별 stem. 비어 있으면 선별과 비교하지 않습니다.
        raw_stems: 소스별로 raw/에 있는 stem

    Returns:
        gates: 실패 메시지 목록
        table: 소스별 요약
    """
    gates = []
    table = {}
    for source in ALL_SOURCES:
        source_rows = [row for row in rows if row['source'] == source]
        stems = raw_stems[source]
        selected = selections.get(source)
        if selected is not None:
            extra = stems - selected
            missing = selected - stems
            if extra:
                gates.append(f'{source}: 선별에 없는 파일 {len(extra)}개 (예: {sorted(extra)[:3]})')
            if missing and (not pilot or not stems):
                gates.append(f'{source}: 선별했지만 없는 파일 {len(missing)}개 (예: {sorted(missing)[:3]})')
        elif not stems and source != REAL_VAL:
            gates.append(f'{source}: 파일이 하나도 없습니다')
        if not source_rows:
            continue
        adjusted300 = [fraction_above(row, 300.0 / gains[row['relpath']]) for row in source_rows]
        adjusted1000 = [fraction_above(row, 1000.0 / gains[row['relpath']]) for row in source_rows]
        seam_bad = float(np.mean([row['seam'] > 3.0 for row in source_rows]))
        hole = float(np.mean([row['floor_hole'] for row in source_rows]))
        medians = [row['median'] * gains[row['relpath']] for row in source_rows]
        summary = dict(count=len(source_rows), median_p10=float(np.percentile(medians, 10)), median_p50=float(np.median(medians)), median_p90=float(np.percentile(medians, 90)),
                       frac300=float(np.median(adjusted300)), frac1000=float(np.median(adjusted1000)), seam_bad=seam_bad, floor_hole=hole, gamma_slope=slopes.get(source))
        if source in PSEUDO_SOURCES:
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
    return gates, table


def load_selections(selection_dir: str, structured3d_root: str = None) -> tuple:
    """
    선별 CSV를 읽습니다. 하나라도 없으면 누락 검사를 할 수 없으므로 멈춥니다.

    Returns:
        selections: 소스별 stem 집합. 실사는 split 열에 따라 real과 real_val로 나눕니다.
        ldr_paths: 소스별 {stem: 원본 LDR 경로}. structured3d_root를 준 경우에만 채웁니다.
    """
    rows = {}
    paths = {name: os.path.join(selection_dir, f'{name}.csv') for name in PSEUDO_SOURCES + ('real',)}
    absent = [path for path in paths.values() if not os.path.isfile(path)]
    if absent:
        raise click.ClickException(f'선별 CSV가 없습니다. --selection_dir를 확인하세요: {absent}')
    for name, path in paths.items():
        with open(path, 'rt', newline='') as f:
            rows[name] = list(csv.DictReader(f))
    selections = {source: {row['stem'] for row in rows[source]} for source in PSEUDO_SOURCES}
    selections['real'] = {row['stem'] for row in rows['real'] if row['split'] == 'train'}
    selections[REAL_VAL] = {row['stem'] for row in rows['real'] if row['split'] == 'val'}

    ldr_paths = {}
    if structured3d_root and rows['structured3d'] and 'relpath' in rows['structured3d'][0]:
        ldr_paths['structured3d'] = {row['stem']: os.path.join(structured3d_root, row['relpath']) for row in rows['structured3d']}
    return selections, ldr_paths


def write_contact_sheet(rows: list, gains: dict, out_root: str, source: str, columns: int = 6, tiles: int = 24) -> None:
    from training.tonemapping import hdr_to_uint8
    import torch
    source_rows = [row for row in rows if row['source'] == source]
    if not source_rows:
        return
    picks = source_rows[::max(1, len(source_rows) // tiles)][:tiles]
    images = []
    for row in picks:
        rgb = read_exr(os.path.join(out_root, row['relpath']))[..., :3] * gains[row['relpath']]
        rgb = cv2.resize(rgb.astype(np.float32), (256, 128), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)[None].copy())
        images.append(hdr_to_uint8(tensor)[0].numpy().transpose(1, 2, 0))
    while len(images) % columns != 0:
        images.append(np.zeros_like(images[0]))
    grid = np.concatenate([np.concatenate(images[i:i + columns], axis=1) for i in range(0, len(images), columns)], axis=0)
    cv2.imwrite(os.path.join(out_root, f'contact_{source}.png'), grid[..., ::-1])


def list_raw_files(raw_root: str, source: str) -> list:
    """소스별 EXR 목록. raw/real에 train/ 또는 val/이 있으면 각각 real과 real_val로 읽습니다."""
    root = Path(raw_root)
    source_dir = root / source
    if source in REAL_SOURCES:
        real_dir = root / 'real'
        flat = [p for p in real_dir.glob('*') if p.suffix.lower() == '.exr'] if real_dir.is_dir() else []
        if (real_dir / 'train').is_dir() or (real_dir / 'val').is_dir():
            if flat:
                raise click.ClickException(f'{real_dir}에 train/val 폴더와 EXR 파일이 섞여 있습니다. 파일을 한쪽 폴더로 옮기세요.')
            source_dir = real_dir / ('val' if source == REAL_VAL else 'train')
        else:
            return sorted(flat) if source == 'real' else []
    return sorted(p for p in source_dir.glob('*') if p.suffix.lower() == '.exr') if source_dir.is_dir() else []


def write_manifest(path: str, rows: list, gains: dict) -> None:
    with open(path, 'wt', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['relpath', 'source', 'gain', 'median', 'p99', 'p999', 'max', 'frac300', 'frac1000'])
        writer.writeheader()
        for row in rows:
            gain = gains[row['relpath']]
            writer.writerow(dict(relpath=row['relpath'], source=row['source'], gain=gain, median=row['median'], p99=quantile_of(row, 0.99), p999=quantile_of(row, 0.999),
                                 max=row['max'], frac300=fraction_above(row, 300.0 / gain), frac1000=fraction_above(row, 1000.0 / gain)))


def ingest_dataset(raw_root: str, selection_dir: str, laval_root: str, laval_split: str, out_root: str,
                   res: int = 512, pilot: int = None, ldr_root: str = None, force: bool = False, seed: int = 0,
                   structured3d_root: str = None):
    """
    Args:
        structured3d_root: 주면 Structured3D 선별 CSV의 relpath로 원본 PNG를 찾아 감마 검사에 씁니다.

    Returns:
        dict(gates, table, reference, rejected, manifest): manifest는 게이트 통과 또는 force일 때 경로이고, 아니면 None
    """
    selections, ldr_paths = {}, {}
    if selection_dir:
        selections, ldr_paths = load_selections(selection_dir, structured3d_root)
    else:
        print('--selection_dir가 없어 선별 목록과 비교하지 않습니다')
    raw_files = {source: list_raw_files(raw_root, source) for source in ALL_SOURCES}
    print('raw 파일: ' + ', '.join(f'{source} {len(files)}장' for source, files in raw_files.items()))

    os.makedirs(out_root, exist_ok=True)
    reference = laval_reference(laval_root, laval_split, os.path.join(out_root, 'laval_reference.json'))
    print(f"앵커(Laval train 이미지별 휘도 중앙값의 중앙값): {reference['anchor']:.3f} cd/m²")

    conversion = {}
    conversion_path = os.path.join(raw_root, 'conversion.json')
    if os.path.isfile(conversion_path):
        with open(conversion_path, 'rt', encoding='utf-8-sig') as f:  # 메모장으로 저장하면 앞에 BOM이 붙을 수 있다
            conversion = json.load(f)

    rng = np.random.default_rng(seed)
    cache_path = os.path.join(out_root, 'ingest_cache.jsonl')
    cache = _load_cache(cache_path)
    rows = []
    rejected = []
    raw_stems = {source: {p.stem for p in files} for source, files in raw_files.items()}
    with open(cache_path, 'at') as cache_file:
        for source, files in raw_files.items():
            if pilot is not None and len(files) > pilot:
                files = [files[i] for i in sorted(rng.choice(len(files), size=pilot, replace=False))]
            for path in tqdm(files, desc=f'ingest {source}'):
                relpath = f'{source}/{path.stem}.exr'
                if relpath in cache and _is_reusable(cache[relpath], path, res, out_root):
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
    if ldr_root or ldr_paths:
        for source in PSEUDO_SOURCES:
            slopes[source] = _gamma_slope(rows, source, out_root, ldr_root, ldr_paths.get(source))
        skipped = [source for source in PSEUDO_SOURCES if slopes[source] is None and any(row['source'] == source for row in rows)]
        if skipped:
            print(f'감마 검사 생략 (원본 LDR을 찾지 못함): {skipped}')
    gates, table = evaluate_gates(rows, gains, reference, selections, raw_stems, conversion, pilot is not None, slopes)
    if rejected:
        gates.append(f'거부된 파일이 {len(rejected)}개 있습니다 (stats.json의 rejected)')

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
        print(f'거부된 파일 {len(rejected)}개 (전체 목록은 stats.json):')
        for item in rejected[:5]:
            print(f"  {item['file']}: {item['reason']}")

    manifest_path = os.path.join(out_root, 'manifest.csv')
    val_path = os.path.join(out_root, 'manifest_val.csv')
    if gates:
        print(f'\n게이트 실패 {len(gates)}건' + (' (--force로 통과):' if force else ':'))
        for gate in gates:
            print(f'  - {gate}')
    if gates and not force:
        print('manifest를 만들지 않았습니다. 300, 1000 cd/m² 이상 비율만 남았을 때 --force로 통과시키세요.')
        for stale in (manifest_path, val_path):
            if os.path.isfile(stale):
                os.remove(stale)
        return dict(gates=gates, table=table, reference=reference, rejected=rejected, manifest=None)

    train_rows = [row for row in rows if row['source'] != REAL_VAL]
    val_rows = [row for row in rows if row['source'] == REAL_VAL]
    write_manifest(manifest_path, train_rows, gains)
    print(f'\nmanifest: {manifest_path} ({len(train_rows)}장)')
    if val_rows:
        write_manifest(val_path, val_rows, gains)
        print(f'검증용 실사 manifest: {val_path} ({len(val_rows)}장, 학습에 쓰지 않음)')
    elif os.path.isfile(val_path):
        os.remove(val_path)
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
@click.option('--corrupted_list', default=None, help='제외할 이미지 경로의 JSON 배열')
@click.option('--check', is_flag=True, help='첫 10씬의 매핑률과 유형 분포만 출력')
@click.option('--force', is_flag=True, help='매핑률이 낮아도 계속')
@click.option('--seed', type=int, default=0)
@click.option('--out', default=None, help='출력 CSV')
def select_structured3d_command(root, target, config, lighting, corrupted_list, check, force, seed, out):
    """집마다 방 유형(거실, 침실, 주방, 욕실)별 대표 1장을 고릅니다. 읽히지 않는 PNG는 같은 집의 다른 방으로 바꿉니다."""
    corrupted = load_corrupted_list(corrupted_list) if corrupted_list else set()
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
    items, mapped, total = scan_structured3d(root, config, lighting, corrupted=corrupted)
    unreadable = []

    def is_valid(item):
        if is_readable_png(os.path.join(root, item[4])):
            return True
        unreadable.append(item[4])
        return False

    selected = select_structured3d_items(items, target, seed=seed, is_valid=is_valid)
    if unreadable:
        print(f'읽히지 않아 제외한 PNG {len(unreadable)}개. 예: {unreadable[:3]}')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'wt', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['stem', 'scene', 'room', 'type', 'relpath'])
        writer.writerows(selected)
    types = {}
    for item in selected:
        types[item[3]] = types.get(item[3], 0) + 1
    print(f'전체 {total}개 중 {len(selected)}개 선택. 유형별: {dict(sorted(types.items()))}')
    if len(selected) < target:
        print(f'목표 {target}개보다 {target - len(selected)}개 적습니다. 집마다 유형별 1장 규칙으로 고를 수 있는 전부입니다.')


@cli.command('select-highlight')
@click.option('--candidates', required=True, help='select-realsee 또는 select-structured3d 출력 CSV. 계산한 sat_up 열을 여기에 저장한다')
@click.option('--ldr_root', default=None, help='원본 LDR 폴더. CSV에 relpath가 있으면 그 경로, 없으면 <stem>.jpg를 읽는다')
@click.option('--min_sat', type=float, default=0.0002, help='남길 최소 sat_up [기본값: 0.0002]')
@click.option('--workers', type=int, default=8, help='읽기 스레드 수 [기본값: 8]')
@click.option('--out', required=True, help='출력 CSV')
def select_highlight_command(candidates, ldr_root, min_sat, workers, out):
    """위쪽에 포화된 광원이 보이는 이미지만 남깁니다. 기준을 바꿔 다시 돌릴 때는 이미지를 읽지 않습니다."""
    if os.path.abspath(candidates) == os.path.abspath(out):
        raise click.UsageError('--out은 --candidates와 다른 파일이어야 합니다')
    rows, kept = select_highlight_rows(candidates, ldr_root, min_sat, workers)
    write_rows(candidates, rows)
    if not kept:
        raise click.ClickException(f'sat_up이 {min_sat} 이상인 이미지가 없습니다')
    write_rows(out, kept)
    print(f"후보 {len(rows)}개 중 {len(kept)}개 선택 ({len(kept) / len(rows):.1%}), 씬 {len({row['scene'] for row in rows})}개 중 {len({row['scene'] for row in kept})}개")
    if 'type' in rows[0]:
        print('유형별:', {t: sum(row['type'] == t for row in kept) for t in sorted({row['type'] for row in rows})})


@cli.command('ingest')
@click.option('--raw_root', required=True, help='변환 결과 루트 (raw/)')
@click.option('--selection_dir', default=None, help='선별 CSV 디렉토리')
@click.option('--laval_root', required=True, help='Laval 512×1024 디렉토리')
@click.option('--laval_split', required=True, help='Laval 분할 JSON')
@click.option('--out_root', required=True, help='출력 루트')
@click.option('--res', type=int, default=512, help='출력 높이 [기본값: 512]')
@click.option('--pilot', type=int, default=None, help='소스별 N장만 처리')
@click.option('--ldr_root', default=None, help='원본 LDR 루트. <ldr_root>/<소스>/<stem>.jpg|png (감마 인코딩 검사용)')
@click.option('--structured3d_root', default=None, help='Structured3D 루트. 선별 CSV의 relpath로 원본 PNG를 찾는다 (감마 인코딩 검사용)')
@click.option('--force', is_flag=True, help='게이트에 걸려도 manifest를 만든다. 실패한 게이트가 하이라이트뿐일 때만 쓴다')
def ingest_command(raw_root, selection_dir, laval_root, laval_split, out_root, res, pilot, ldr_root, structured3d_root, force):
    """변환 결과를 검증하고 학습용 데이터와 manifest.csv를 만듭니다."""
    result = ingest_dataset(raw_root, selection_dir, laval_root, laval_split, out_root, res=res, pilot=pilot, ldr_root=ldr_root, force=force,
                            structured3d_root=structured3d_root)
    if result['manifest'] is None:
        sys.exit(1)


if __name__ == '__main__':
    cli()
