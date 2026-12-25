import csv
import io
import json
import os
import zipfile

import cv2
import numpy as np
import pytest
from click.testing import CliRunner

from data_preprocessing import prepare_stage1 as ps
from data_preprocessing.prepare_datasets import make_laval_split, prepare_laval_photometric, validate_dataset
from skylibs import ezexr
from training.dataset import HDRMixedDataset
from utils.hdr_utils import write_radiance_hdr


def smooth_pano(h, w, base=1.0, bright=0.0, seed=0):
    """이음새가 이어지는 합성 파노라마. bright를 주면 창 영역을 넣는다."""
    rng = np.random.default_rng(seed)
    lon = (np.arange(w) + 0.5) / w * 2 * np.pi
    lat = (np.arange(h) + 0.5) / h * np.pi
    value = base * (1.5 + np.cos(lon + rng.uniform(0, 6))[None, :] * np.sin(lat)[:, None])
    rgb = np.stack([value, value * 0.9, value * 0.8], axis=2).astype(np.float32)
    if bright:
        rgb[h // 4:h // 2, w // 4:w // 3] = bright
    return rgb


def build_tree(root, counts=None, res=32, pseudo_bright=2000.0):
    counts = counts or dict(structured3d=6, realsee=8, real=2)
    raw = root / 'raw'
    selection = root / 'selection'
    selection.mkdir()
    for source, n in counts.items():
        (raw / source).mkdir(parents=True)
        stems = []
        for i in range(n):
            stem = f'scene_{i:05d}__{i}' if source != 'real' else f'hdri{i}'
            bright = pseudo_bright / 50 if source != 'real' else 500.0
            ezexr.imwrite(str(raw / source / f'{stem}.exr'), smooth_pano(res * 2, res * 4, base=0.3 if source != 'real' else 5.0 + i, bright=bright, seed=i))
            stems.append(stem)
        if source != 'real':
            with open(selection / f'{source}.csv', 'wt', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['stem'])
                writer.writerows([[s] for s in stems])
    (raw / 'conversion.json').write_text(json.dumps({s: dict(model='fake') for s in ps.PSEUDO_SOURCES}))

    laval = root / 'laval'
    laval.mkdir()
    names = []
    for i in range(4):
        rgb = smooth_pano(res, res * 2, base=8.0 + i, bright=1500.0, seed=i)
        rgb[int(res * 0.9):] = 0
        ezexr.imwrite(str(laval / f'A{i}-x.exr'), rgb)
        names.append(f'A{i}-x.exr')
    split = root / 'split.json'
    split.write_text(json.dumps(dict(train=names)))
    return raw, selection, laval, split


def test_ingest_builds_manifest_with_expected_gains(tmp_path):
    raw, selection, laval, split = build_tree(tmp_path)
    out = tmp_path / 'stage1'
    result = ps.ingest_dataset(str(raw), str(selection), str(laval), str(split), str(out), res=32)
    assert result['manifest'] is not None and result['gates'] == []
    rows = list(csv.DictReader(open(result['manifest'], newline='')))
    assert len(rows) == 16
    anchor = result['reference']['anchor']
    by_source = {}
    for row in rows:
        by_source.setdefault(row['source'], []).append(row)
    # pseudo-HDR은 소스당 게인 하나, 실사는 이미지별 게인
    assert len({row['gain'] for row in by_source['realsee']}) == 1
    assert len({row['gain'] for row in by_source['real']}) == 2
    assert abs(float(np.median([float(r['median']) * float(r['gain']) for r in by_source['realsee']])) - anchor) < 1e-3 * anchor
    for row in by_source['real']:
        assert abs(float(row['median']) * float(row['gain']) - anchor) < 1e-3 * anchor
    # 출력은 512x1024에 해당하는 크기의 float32
    sample = ezexr.imread(str(out / rows[0]['relpath']))
    assert sample.shape == (32, 64, 3) and sample.dtype == np.float32
    assert (out / 'contact_realsee.png').is_file() and (out / 'stats.json').is_file()
    # 학습 데이터셋이 그대로 읽는다
    ds = HDRMixedDataset(str(out), target_height=32, target_width=64, tilt_prob=0.0, xflip=True, use_labels=False)
    assert len(ds) == 2 * (6 + 8 + 2 * 12)
    assert ds[0][0].shape == (3, 32, 64)


def test_ingest_is_resumable(tmp_path):
    raw, selection, laval, split = build_tree(tmp_path)
    out = tmp_path / 'stage1'
    ps.ingest_dataset(str(raw), str(selection), str(laval), str(split), str(out), res=32)
    first = (out / 'realsee' / 'scene_00000__0.exr').stat().st_mtime_ns
    result = ps.ingest_dataset(str(raw), str(selection), str(laval), str(split), str(out), res=32)
    assert result['manifest'] is not None
    assert (out / 'realsee' / 'scene_00000__0.exr').stat().st_mtime_ns == first


@pytest.mark.parametrize('case,reason', [
    ('ratio', '2:1'), ('small', '높이'), ('nan', '비유한'), ('negative', '음수'), ('black', '검정'), ('channels', 'RGB'),
])
def test_ingest_rejects_bad_files(tmp_path, case, reason):
    raw, selection, laval, split = build_tree(tmp_path)
    bad = raw / 'real' / 'bad.exr'
    rgb = smooth_pano(64, 128)
    if case == 'ratio':
        ezexr.imwrite(str(bad), rgb[:, :100])
    elif case == 'small':
        ezexr.imwrite(str(bad), smooth_pano(16, 32))
    elif case == 'nan':
        rgb[0, 0, 0] = np.nan
        ezexr.imwrite(str(bad), rgb)
    elif case == 'negative':
        rgb[:20] = -1
        ezexr.imwrite(str(bad), rgb)
    elif case == 'black':
        ezexr.imwrite(str(bad), np.zeros_like(rgb))
    elif case == 'channels':
        ezexr.imwrite(str(bad), rgb[..., :2], channel_names=['U', 'V'])
    result = ps.ingest_dataset(str(raw), str(selection), str(laval), str(split), str(tmp_path / 'stage1'), res=32)
    assert any('bad.exr' in r['file'] and reason in r['reason'] for r in result['rejected'])


def test_ingest_gate_on_missing_highlights_blocks_manifest(tmp_path):
    raw, selection, laval, split = build_tree(tmp_path, pseudo_bright=0.0)
    out = tmp_path / 'stage1'
    result = ps.ingest_dataset(str(raw), str(selection), str(laval), str(split), str(out), res=32)
    assert result['manifest'] is None
    assert any('300 cd/m²' in gate for gate in result['gates'])
    assert not (out / 'manifest.csv').exists()
    forced = ps.ingest_dataset(str(raw), str(selection), str(laval), str(split), str(out), res=32, force=True)
    assert forced['manifest'] is not None


def test_ingest_gate_on_selection_mismatch_and_conversion(tmp_path):
    raw, selection, laval, split = build_tree(tmp_path)
    ezexr.imwrite(str(raw / 'realsee' / 'extra__1.exr'), smooth_pano(64, 128, base=0.3, bright=20.0))
    (raw / 'conversion.json').unlink()
    result = ps.ingest_dataset(str(raw), str(selection), str(laval), str(split), str(tmp_path / 'stage1'), res=32)
    assert any('선별에 없는' in gate for gate in result['gates'])
    assert any('conversion.json' in gate for gate in result['gates'])


def test_ingest_gate_on_seam_and_floor_hole(tmp_path):
    raw, selection, laval, split = build_tree(tmp_path)
    for path in (raw / 'realsee').glob('*.exr'):
        rgb = ezexr.imread(str(path))
        rgb[:, :rgb.shape[1] // 2] *= 50
        rgb[int(rgb.shape[0] * 0.9):] = 0
        ezexr.imwrite(str(path), rgb)
    result = ps.ingest_dataset(str(raw), str(selection), str(laval), str(split), str(tmp_path / 'stage1'), res=32)
    assert any('이음새' in gate for gate in result['gates'])
    assert any('바닥 결손' in gate for gate in result['gates'])


def test_ingest_gamma_gate(tmp_path):
    raw, selection, laval, split = build_tree(tmp_path)
    ldr = tmp_path / 'ldr' / 'realsee'
    ldr.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for path in (raw / 'realsee').glob('*.exr'):
        srgb = rng.uniform(0.3, 0.8, (1, 128, 3)).repeat(64, 0)
        cv2.imwrite(str(ldr / f'{path.stem}.png'), (srgb * 255).astype(np.uint8))
        linear = ((srgb + 0.055) / 1.055) ** 2.4
        ezexr.imwrite(str(path), (srgb if 'scene' in path.stem else linear).astype(np.float32))  # 감마가 남은 출력
    result = ps.ingest_dataset(str(raw), str(selection), str(laval), str(split), str(tmp_path / 'stage1'), res=32, ldr_root=str(tmp_path / 'ldr'))
    assert any('기울기' in gate for gate in result['gates'])


def test_pilot_limits_each_source(tmp_path):
    raw, selection, laval, split = build_tree(tmp_path)
    result = ps.ingest_dataset(str(raw), str(selection), str(laval), str(split), str(tmp_path / 'stage1'), res=32, pilot=3)
    assert result['table']['realsee']['count'] == 3 and result['table']['real']['count'] == 2


def test_fraction_above_tracks_threshold():
    rgb = np.full((10, 10, 3), 100.0, dtype=np.float32)
    rgb[:2] = 2000.0
    stats = ps.image_stats(rgb)
    assert abs(ps.fraction_above(stats, 1000.0) - 0.2) < 1e-6
    assert abs(ps.fraction_above(stats, 10.0) - 1.0) < 1e-6
    assert ps.fraction_above(stats, 1e5) == 0.0


def test_fps_picks_far_points_and_merge_respects_target():
    points = np.array([[0.0], [0.1], [10.0], [5.0], [0.2]])
    order, radius = ps.farthest_point_sampling(points, 3)
    assert radius[0] == float('inf') and set(order) == {3, 0, 2} and radius[1] >= radius[2]
    rows = [[dict(stem=f's{i}_{j}', scene=f's{i}', radius=float('inf') if j == 0 else 1.0 / (j + i)) for j in range(3)] for i in range(4)]
    selected = ps.merge_realsee_rows(rows, 6)
    assert len(selected) == 6
    assert {row['scene'] for row in selected} == {'s0', 's1', 's2', 's3'}  # 모든 씬의 시드가 먼저 들어간다


def test_depth_descriptor_distance_is_log_depth_rms():
    def png(value):
        ok, data = cv2.imencode('.png', np.full((32, 64), value, dtype=np.uint16))
        return data.tobytes()
    a = ps.depth_descriptor(png(5000), 5000.0)
    b = ps.depth_descriptor(png(10000), 5000.0)
    assert abs(np.linalg.norm(a - b) - (np.log(2.1) - np.log(1.1))) < 1e-3


def _fake_realsee_zip(tmp_path):
    buffer = io.BytesIO()
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(buffer, 'w') as z:
        for scene in ['synthetic_scene_00001', 'synthetic_scene_00002']:
            for vp in range(5):
                base = f'synthetic_data/{scene}/viewpoints/{vp}/'
                ok, data = cv2.imencode('.png', (rng.uniform(1000, 30000, (32, 64))).astype(np.uint16))
                z.writestr(base + 'depth_image.png', data.tobytes())
                z.writestr(base + 'depth_scale.txt', '5000.0\n')
                z.writestr(base + 'extrinsics.txt', '1 0 0 1\n0 1 0 2\n0 0 1 3\n0 0 0 1\n')
                z.writestr(base + 'floor.txt', '0')
                ok, jpg = cv2.imencode('.jpg', np.full((16, 32, 3), vp * 10, dtype=np.uint8))
                z.writestr(base + 'panoImage_1600.jpg', jpg.tobytes())
    data = buffer.getvalue()
    size = len(data) // 3 + 1
    for i in range(3):
        (tmp_path / f'pack.zip.{i + 1:03d}').write_bytes(data[i * size:(i + 1) * size])
    return str(tmp_path / 'pack.zip.*')


def test_realsee_selection_and_extract_from_split_zip_and_resume(tmp_path):
    zip_glob = _fake_realsee_zip(tmp_path)
    out = str(tmp_path / 'sel' / 'realsee.csv')
    rows = ps.select_realsee_from_zip(zip_glob, out, target=6, per_scene_cap=4)
    assert len(rows) == 6 and rows[0]['cam_x'] == 1.0
    saved = list(csv.DictReader(open(out, newline='')))
    assert {row['stem'] for row in saved} == {row['stem'] for row in rows}
    # 부분 결과로 이어서 실행해도 같은 결과
    assert ps.select_realsee_from_zip(zip_glob, out, target=6, per_scene_cap=4) == rows
    assert ps.extract_realsee_from_zip(out, zip_glob, str(tmp_path / 'ldr')) == 6
    assert ps.extract_realsee_from_zip(out, zip_glob, str(tmp_path / 'ldr')) == 0
    assert len(os.listdir(tmp_path / 'ldr')) == 6


def _fake_structured3d(root, scenes=4):
    types = ['living room', 'bedroom', 'bedroom', 'kitchen', 'door']
    for s in range(scenes):
        scene = root / f'scene_{s:05d}'
        (scene / '2D_rendering').mkdir(parents=True)
        semantics = []
        for r, room_type in enumerate(types):
            semantics.append(dict(ID=r, type=room_type))
            image = scene / '2D_rendering' / str(r) / 'panorama' / 'full' / 'rgb_rawlight.png'
            image.parent.mkdir(parents=True)
            image.write_bytes(b'x')
        (scene / 'annotation_3d.json').write_text(json.dumps(dict(semantics=semantics)))


def test_structured3d_uniform_by_room_type(tmp_path):
    _fake_structured3d(tmp_path)
    items, mapped, total = ps.scan_structured3d(str(tmp_path))
    assert mapped == total == 20 and len(items) == 16  # door 제외
    selected = ps.select_structured3d_items(items, 9)
    counts = {}
    for item in selected:
        counts[item[3]] = counts.get(item[3], 0) + 1
    assert sum(counts.values()) == 9 and max(counts.values()) - min(counts.values()) <= 1
    assert len({item[1] for item in selected if item[3] == 'kitchen'}) == counts['kitchen']  # 씬이 고르게 쓰인다


def test_water_fill_exhausts_small_groups():
    quota = ps.water_fill(dict(a=2, b=10, c=10), 12)
    assert quota['a'] == 2 and sum(quota.values()) == 12 and abs(quota['b'] - quota['c']) <= 1
    assert sum(ps.water_fill(dict(a=2, b=3), 100).values()) == 5


def test_structured3d_cli_check_and_low_mapping_stops(tmp_path):
    _fake_structured3d(tmp_path)
    runner = CliRunner()
    assert '1.000' in runner.invoke(ps.cli, ['select-structured3d', '--root', str(tmp_path), '--check']).output
    out = str(tmp_path / 'out.csv')
    ok = runner.invoke(ps.cli, ['select-structured3d', '--root', str(tmp_path), '--target', '5', '--out', out])
    assert ok.exit_code == 0 and len(list(csv.DictReader(open(out, newline='')))) == 5
    annotation = tmp_path / 'scene_00000' / 'annotation_3d.json'
    for scene in tmp_path.glob('scene_*'):
        (scene / 'annotation_3d.json').write_text(json.dumps(dict(semantics=[])))
    assert runner.invoke(ps.cli, ['select-structured3d', '--root', str(tmp_path), '--out', out]).exit_code != 0
    assert annotation.exists()


def test_split_uses_prefix_groups_and_lists(tmp_path):
    data = tmp_path / 'data'
    data.mkdir()
    names = ['A-1.exr', 'A-2.exr', 'B-1.exr', 'C-1.exr', 'D-1.exr', 'E-1.exr']
    for name in names:
        (data / name).write_bytes(b'')
    (tmp_path / 'tr.txt').write_text('A\n')
    (tmp_path / 'te.txt').write_text('B\n')
    (tmp_path / 'sel.txt').write_text('B-1\nZ-1\n')
    split = make_laval_split(str(data), str(tmp_path / 'split.json'), val_files=1, train_list=str(tmp_path / 'tr.txt'), test_list=str(tmp_path / 'te.txt'), selected_list=str(tmp_path / 'sel.txt'))
    assert set(split['train']) >= {'A-1.exr', 'A-2.exr'} and split['test'] == ['B-1.exr'] and split['test_selected'] == ['B-1.exr']
    assert len(split['val']) == 1 and not set(split['val']) & set(split['train'])
    assert sum(len(split[k]) for k in ('train', 'val', 'test')) == len(names)


def test_real_laval_split_file_is_prefix_disjoint():
    split = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'data_splits', 'laval_split.json')))
    prefixes = {key: {name.split('-')[0] for name in split[key]} for key in ('train', 'val', 'test')}
    assert not (prefixes['train'] & prefixes['test']) and not (prefixes['train'] & prefixes['val']) and not (prefixes['val'] & prefixes['test'])
    assert set(split['test_selected']) <= set(split['test'])
    assert (len(split['train']), len(split['val']), len(split['test'])) == (1896, 100, 310)


def test_prepare_laval_handles_hdr_exposure_case_and_collision(tmp_path):
    src = tmp_path / 'src'
    src.mkdir()
    ezexr.imwrite(str(src / 'a.EXR'), np.full((16, 32, 3), 7.0, dtype=np.float32))
    write_radiance_hdr(str(src / 'b.hdr'), np.full((16, 32, 3), 179.0, dtype=np.float32))
    out = tmp_path / 'out'
    assert prepare_laval_photometric(str(src), str(out), (8, 16)) == 2
    assert abs(ezexr.imread(str(out / 'a.exr')).mean() - 7.0) < 1e-3
    assert abs(ezexr.imread(str(out / 'b.exr')).mean() - 179.0) < 3.0
    assert validate_dataset(str(out), (8, 16, 3))[0] == 2
    assert prepare_laval_photometric(str(src), str(out), (8, 16)) == 0  # 이미 있으면 건너뜀
    write_radiance_hdr(str(src / 'a.hdr'), np.ones((16, 32, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        prepare_laval_photometric(str(src), str(out), (8, 16))


def test_split_file_retries_transient_enomem(tmp_path, monkeypatch):
    import errno
    import time
    monkeypatch.setattr(time, 'sleep', lambda _seconds: None)
    path = tmp_path / 'part.001'
    path.write_bytes(bytes(range(256)) * 4)

    class FlakyHandle:
        def __init__(self, handle, failures):
            self.handle, self.failures = handle, failures
        def seek(self, offset):
            return self.handle.seek(offset)
        def read(self, size):
            if self.failures > 0:
                self.failures -= 1
                self.handle.read(1)  # 실패한 읽기가 위치를 옮겨도 다시 맞춰야 한다
                raise OSError(errno.ENOMEM, 'Cannot allocate memory')
            return self.handle.read(size)
        def close(self):
            self.handle.close()

    split = ps.SplitFile([str(path)])
    split.handles[str(path)] = FlakyHandle(open(path, 'rb'), failures=2)
    buffer = bytearray(16)
    split.seek(10)
    assert split.readinto(buffer) == 16
    assert bytes(buffer) == bytes(range(10, 26))

    split.handles[str(path)].failures = 100
    with pytest.raises(OSError):
        split.readinto(bytearray(4))
    split.close()


def test_split_file_short_read_after_enomem_stays_in_part(tmp_path, monkeypatch):
    """재시도로 짧게 읽어도 이어 읽은 결과가 파트 경계까지 원본과 같아야 합니다."""
    import errno
    import time
    monkeypatch.setattr(time, 'sleep', lambda _seconds: None)
    payload = os.urandom(600 * 1024)
    paths = [tmp_path / 'part.001', tmp_path / 'part.002']
    paths[0].write_bytes(payload[:400 * 1024])
    paths[1].write_bytes(payload[400 * 1024:])

    class FailOnce:
        def __init__(self, handle):
            self.handle, self.failed = handle, False
        def seek(self, offset):
            return self.handle.seek(offset)
        def read(self, size):
            if not self.failed:
                self.failed = True
                raise OSError(errno.ENOMEM, 'Cannot allocate memory')
            return self.handle.read(size)
        def close(self):
            self.handle.close()

    split = ps.SplitFile([str(p) for p in paths])
    for p in paths:
        split.handles[str(p)] = FailOnce(open(p, 'rb'))
    reader = io.BufferedReader(split, buffer_size=1 << 20)
    reader.seek(100)
    assert reader.read(len(payload) - 100) == payload[100:]
    split.close()
