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
        with open(selection / f'{source}.csv', 'wt', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['stem', 'split'] if source == 'real' else ['stem'])
            writer.writerows([[s, 'train'] if source == 'real' else [s] for s in stems])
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
    assert len(ds) == 2 * (6 + 8 + 2)
    assert ds[0][0].shape == (3, 32, 64)


def test_ingest_is_resumable(tmp_path):
    raw, selection, laval, split = build_tree(tmp_path)
    out = tmp_path / 'stage1'
    ps.ingest_dataset(str(raw), str(selection), str(laval), str(split), str(out), res=32)
    first = (out / 'realsee' / 'scene_00000__0.exr').stat().st_mtime_ns
    result = ps.ingest_dataset(str(raw), str(selection), str(laval), str(split), str(out), res=32)
    assert result['manifest'] is not None
    assert (out / 'realsee' / 'scene_00000__0.exr').stat().st_mtime_ns == first


def test_ingest_redoes_changed_or_broken_files(tmp_path):
    raw, selection, laval, split = build_tree(tmp_path)
    out = tmp_path / 'stage1'
    args = [str(raw), str(selection), str(laval), str(split), str(out)]
    ps.ingest_dataset(*args, res=32)
    changed, truncated, kept = [out / 'realsee' / f'scene_{i:05d}__{i}.exr' for i in range(3)]
    before = ezexr.imread(str(changed)).copy()
    kept_time = kept.stat().st_mtime_ns

    ezexr.imwrite(str(raw / 'realsee' / changed.name), smooth_pano(64, 128, base=0.9, bright=40.0))  # 다시 변환한 파일
    truncated.write_bytes(b'')                                                                         # 쓰다가 끊긴 파일
    with open(out / 'ingest_cache.jsonl', 'at') as f:
        f.write('{"relpath": "realsee/')                                                               # 잘린 마지막 줄
    assert ps.ingest_dataset(*args, res=32)['manifest'] is not None
    assert not np.allclose(ezexr.imread(str(changed)), before)
    assert ezexr.imread(str(truncated)).shape == (32, 64, 3)
    assert kept.stat().st_mtime_ns == kept_time

    ps.ingest_dataset(*args, res=64)
    assert ezexr.imread(str(kept)).shape == (64, 128, 3)                                               # --res를 바꾸면 전부 다시 만든다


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
    assert any('거부된 파일이 1개' in gate for gate in result['gates']) and result['manifest'] is None


def _flaky(function, failures, error=None):
    """처음 failures번은 실패하는 함수. error가 없으면 cv2처럼 None을 돌려준다."""
    state = dict(left=failures, calls=0)

    def call(*args, **kwargs):
        state['calls'] += 1
        if state['left'] > 0:
            state['left'] -= 1
            if error is None:
                return None
            raise error
        return function(*args, **kwargs)
    return call, state


def test_reads_are_retried(tmp_path, monkeypatch):
    """OpenEXR은 errno 없이 OSError를 내고 cv2는 None을 돌려준다. 둘 다 다시 읽어야 한다."""
    monkeypatch.setattr(ps.time, 'sleep', lambda _seconds: None)
    exr, png = str(tmp_path / 'a.exr'), str(tmp_path / 'a.png')
    ezexr.imwrite(exr, smooth_pano(8, 16))
    cv2.imwrite(png, np.full((8, 16, 3), 7, np.uint8))

    call, _ = _flaky(ezexr.imread, 3, OSError('Unable to run decoder'))
    monkeypatch.setattr(ps.ezexr, 'imread', call)
    assert ps.read_exr(exr).shape == (8, 16, 3)
    call, state = _flaky(call, 99, OSError('Unable to run decoder'))
    monkeypatch.setattr(ps.ezexr, 'imread', call)
    with pytest.raises(OSError):
        ps.read_exr(exr)
    assert state['calls'] == 4
    with pytest.raises(OSError):
        ps.read_exr(str(tmp_path / 'missing.exr'))
    assert state['calls'] == 5                              # 없는 파일은 기다리지 않는다

    call, _ = _flaky(cv2.imread, 3)
    monkeypatch.setattr(ps.cv2, 'imread', call)
    assert (ps.read_ldr(png) == 7).all()
    monkeypatch.setattr(ps.cv2, 'imread', _flaky(call, 99)[0])
    with pytest.raises(Exception, match='a.png'):
        ps.read_ldr(png)


def test_ingest_survives_transient_read_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(ps.time, 'sleep', lambda _seconds: None)
    raw, selection, laval, split = build_tree(tmp_path)
    real_imread, seen = ezexr.imread, set()

    def fail_first_read(path, *args, **kwargs):
        if path not in seen:
            seen.add(path)
            raise OSError('Unable to run decoder')
        return real_imread(path, *args, **kwargs)
    monkeypatch.setattr(ps.ezexr, 'imread', fail_first_read)
    result = ps.ingest_dataset(str(raw), str(selection), str(laval), str(split), str(tmp_path / 'stage1'), res=32)
    assert result['rejected'] == [] and result['gates'] == []


def test_ingest_gate_on_missing_highlights_blocks_manifest(tmp_path, capsys):
    raw, selection, laval, split = build_tree(tmp_path, pseudo_bright=0.0)
    out = tmp_path / 'stage1'
    result = ps.ingest_dataset(str(raw), str(selection), str(laval), str(split), str(out), res=32)
    assert result['manifest'] is None
    assert any('300 cd/m²' in gate for gate in result['gates'])
    assert not (out / 'manifest.csv').exists()
    capsys.readouterr()
    forced = ps.ingest_dataset(str(raw), str(selection), str(laval), str(split), str(out), res=32, force=True)
    assert forced['manifest'] is not None
    printed = capsys.readouterr().out
    assert forced['gates'] and all(gate in printed for gate in forced['gates'])     # --force여도 무엇을 통과시켰는지 보여 준다


@pytest.mark.parametrize('pilot', [None, 3])
@pytest.mark.parametrize('source', ['structured3d', 'realsee', 'real'])
def test_ingest_gate_on_missing_source(tmp_path, source, pilot):
    raw, selection, laval, split = build_tree(tmp_path)
    (raw / source).rename(tmp_path / 'elsewhere')
    out = str(tmp_path / 'stage1')
    result = ps.ingest_dataset(str(raw), str(selection), str(laval), str(split), out, res=32, pilot=pilot)
    assert result['manifest'] is None and any(gate.startswith(f'{source}: 선별했지만 없는 파일') for gate in result['gates'])
    result = ps.ingest_dataset(str(raw), None, str(laval), str(split), out, res=32, pilot=pilot)
    assert result['manifest'] is None and f'{source}: 파일이 하나도 없습니다' in result['gates']


def test_ingest_stops_when_a_selection_csv_is_missing(tmp_path):
    raw, selection, laval, split = build_tree(tmp_path)
    for wrong in (tmp_path, tmp_path / 'typo'):
        with pytest.raises(Exception, match='real.csv'):
            ps.ingest_dataset(str(raw), str(wrong), str(laval), str(split), str(tmp_path / 'stage1'), res=32)
    (selection / 'real.csv').unlink()
    with pytest.raises(Exception, match='real.csv'):
        ps.ingest_dataset(str(raw), str(selection), str(laval), str(split), str(tmp_path / 'stage1'), res=32)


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


@pytest.mark.parametrize('encoded', [True, False])
def test_ingest_gamma_gate_finds_structured3d_ldr_by_relpath(tmp_path, capsys, encoded):
    raw, selection, laval, split = build_tree(tmp_path)
    s3d = tmp_path / 'Structured3D'
    rng = np.random.default_rng(0)
    rows = []
    for path in (raw / 'structured3d').glob('*.exr'):
        scene, room = path.stem.split('__')
        relpath = f'{scene}/2D_rendering/{room}/panorama/full/rgb_rawlight.png'
        (s3d / relpath).parent.mkdir(parents=True)
        srgb = rng.uniform(0.3, 0.8, (1, 128, 3)).repeat(64, 0)
        cv2.imwrite(str(s3d / relpath), (srgb * 255).astype(np.uint8))
        linear = ((srgb + 0.055) / 1.055) ** 2.4
        ezexr.imwrite(str(path), (srgb if encoded else linear).astype(np.float32))
        rows.append([path.stem, scene, room, 'bedroom', relpath])
    with open(selection / 'structured3d.csv', 'wt', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['stem', 'scene', 'room', 'type', 'relpath'])
        writer.writerows(rows)
    result = ps.ingest_dataset(str(raw), str(selection), str(laval), str(split), str(tmp_path / 'stage1'), res=32, structured3d_root=str(s3d))
    assert result['table']['structured3d']['gamma_slope'] is not None
    assert any(gate.startswith('structured3d: 중간조') for gate in result['gates']) == encoded
    assert result['table']['realsee']['gamma_slope'] is None
    assert "감마 검사 생략 (원본 LDR을 찾지 못함): ['realsee']" in capsys.readouterr().out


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
            cv2.imwrite(str(image), np.full((8, 16, 3), 10 * r + s, dtype=np.uint8))
        (scene / 'annotation_3d.json').write_text(json.dumps(dict(semantics=semantics)))


def test_structured3d_one_room_per_type_and_house(tmp_path):
    _fake_structured3d(tmp_path)
    items, mapped, total = ps.scan_structured3d(str(tmp_path))
    assert mapped == total == 20 and len(items) == 16  # door 제외
    selected = ps.select_structured3d_items(items, 100)
    assert len(selected) == 12  # 4집 × 3유형. 침실이 둘이어도 1장
    assert len({(item[1], item[3]) for item in selected}) == 12
    assert selected == ps.select_structured3d_items(items, 100)
    counts = {}
    for item in ps.select_structured3d_items(items, 9):
        counts[item[3]] = counts.get(item[3], 0) + 1
    assert set(counts.values()) == {3}  # 줄일 때 유형이 고르게 남는다


def test_structured3d_skips_corrupted_and_uses_other_room(tmp_path):
    root = tmp_path / 's3d'
    _fake_structured3d(root)
    rel = 'scene_{:05d}/2D_rendering/{}/panorama/full/rgb_rawlight.png'
    listed = tmp_path / 'corrupted.json'
    listed.write_text(json.dumps(['Structured3D/' + rel.format(0, 1), 'Structured3D/' + rel.format(1, 3)]))
    for scene, room in [(2, 1), (3, 0)]:  # 목록에 없는 손상: 뒷부분이 잘린 PNG
        path = root / rel.format(scene, room)
        path.write_bytes(path.read_bytes()[:-20])
    out = str(tmp_path / 'out.csv')
    result = CliRunner().invoke(ps.cli, ['select-structured3d', '--root', str(root), '--out', out, '--corrupted_list', str(listed)])
    assert result.exit_code == 0, result.output
    picked = {(row['scene'], row['type']): row['room'] for row in csv.DictReader(open(out, newline=''))}
    assert picked['scene_00000', 'bedroom'] == '2' and picked['scene_00002', 'bedroom'] == '2'
    assert ('scene_00001', 'kitchen') not in picked and ('scene_00003', 'living room') not in picked
    assert len(picked) == 10 and '적습니다' in result.output


def _split_real(raw, selection, val=('hdri1',)):
    for name in ('train', 'val'):
        (raw / 'real' / name).mkdir()
    rows = []
    for path in sorted((raw / 'real').glob('*.exr')):
        split = 'val' if path.stem in val else 'train'
        path.rename(raw / 'real' / split / path.name)
        rows.append([path.stem, split])
    with open(selection / 'real.csv', 'wt', newline='') as f:
        csv.writer(f).writerows([['stem', 'split']] + rows)


def test_ingest_keeps_real_val_out_of_training(tmp_path):
    raw, selection, laval, split = build_tree(tmp_path)
    _split_real(raw, selection)
    out = tmp_path / 'stage1'
    result = ps.ingest_dataset(str(raw), str(selection), str(laval), str(split), str(out), res=32)
    assert result['gates'] == []
    train = [row['relpath'] for row in csv.DictReader(open(out / 'manifest.csv', newline=''))]
    val = list(csv.DictReader(open(out / 'manifest_val.csv', newline='')))
    assert 'real/hdri0.exr' in train and not any('hdri1' in p or 'real_val' in p for p in train)
    assert [row['relpath'] for row in val] == ['real_val/hdri1.exr'] and (out / 'real_val' / 'hdri1.exr').is_file()
    assert abs(float(val[0]['median']) * float(val[0]['gain']) - result['reference']['anchor']) < 1e-3 * result['reference']['anchor']
    assert len(HDRMixedDataset(str(out), target_height=32, target_width=64, use_labels=False)) == 6 + 8 + 1


def test_ingest_gate_on_real_val_leak(tmp_path):
    raw, selection, laval, split = build_tree(tmp_path)
    _split_real(raw, selection)
    (raw / 'real' / 'val' / 'hdri1.exr').rename(raw / 'real' / 'train' / 'hdri1.exr')
    result = ps.ingest_dataset(str(raw), str(selection), str(laval), str(split), str(tmp_path / 'stage1'), res=32)
    assert any(gate.startswith('real: 선별에 없는') for gate in result['gates'])
    ezexr.imwrite(str(raw / 'real' / 'stray.exr'), smooth_pano(64, 128))
    with pytest.raises(Exception, match='섞여'):
        ps.list_raw_files(str(raw), 'real')


def test_real_selection_file_matches_confirmed_split():
    rows = list(csv.DictReader(open(os.path.join(os.path.dirname(__file__), '..', 'data_splits', 'selection', 'real.csv'), newline='')))
    assert len({row['stem'] for row in rows}) == 120
    assert sum(row['split'] == 'train' for row in rows) == 108 and sum(row['split'] == 'val' for row in rows) == 12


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


def test_upper_saturation_counts_only_saturated_upper_half(tmp_path):
    def value(edit, size=(512, 1024)):
        image = np.full((*size, 3), 120, np.uint8)
        edit(image)
        path = str(tmp_path / 'pano.png')
        cv2.imwrite(path, image)
        return ps.upper_saturation(path)

    assert value(lambda im: None) == 0
    assert value(lambda im: im.__setitem__(slice(256, None), 255)) == 0                         # 아래쪽 포화는 세지 않는다
    assert value(lambda im: im.__setitem__(slice(0, 256), 255)) == pytest.approx(0.5, abs=1e-6)  # 위쪽 반구 전체
    assert value(lambda im: im.__setitem__((slice(0, 256), slice(None), 2), 250)) == pytest.approx(0.5, abs=1e-6)   # 한 채널만 포화돼도 센다
    assert value(lambda im: im.__setitem__(slice(0, 256), 247)) == 0
    assert value(lambda im: im.__setitem__(slice(0, 400), 255), size=(800, 1600)) == pytest.approx(0.5, abs=2e-3)   # 큰 입력은 줄여서 잰다


@pytest.mark.parametrize('with_relpath', [False, True])
def test_select_highlight_keeps_lit_images_and_reuses_sat_up(tmp_path, with_relpath):
    rows = []
    for i, lit in enumerate([True, False, True, False]):
        image = np.full((512, 1024, 3), 100, np.uint8)
        if lit:
            image[100:130, 200:260] = 255
        stem = f'scene_{i}__r'
        relpath = f'scene_{i}/r/rgb.png' if with_relpath else f'{stem}.jpg'
        (tmp_path / 'ldr' / relpath).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(tmp_path / 'ldr' / relpath), image)
        rows.append(dict(stem=stem, scene=f'scene_{i}', **(dict(type='kitchen', relpath=relpath) if with_relpath else {})))
    candidates, out = str(tmp_path / 'candidates' / 'x.csv'), str(tmp_path / 'x.csv')
    ps.write_rows(candidates, rows)
    args = ['select-highlight', '--candidates', candidates, '--out', out]
    runner = CliRunner()

    assert runner.invoke(ps.cli, args).exit_code != 0       # sat_up도 LDR 경로도 없으면 멈춘다
    result = runner.invoke(ps.cli, args + ['--ldr_root', str(tmp_path / 'ldr')])
    assert result.exit_code == 0, result.output
    with open(out, newline='') as f:
        assert [row['stem'] for row in csv.DictReader(f)] == ['scene_0__r', 'scene_2__r']
    with open(candidates, newline='') as f:
        assert len(list(csv.DictReader(f))) == 4            # 후보는 줄어들지 않는다

    assert runner.invoke(ps.cli, args + ['--min_sat', '0']).exit_code == 0      # 두 번째부터는 이미지를 읽지 않는다
    with open(out, newline='') as f:
        assert len(list(csv.DictReader(f))) == 4
    assert runner.invoke(ps.cli, args + ['--min_sat', '0.9']).exit_code != 0
    assert runner.invoke(ps.cli, args[:2] + [candidates, '--out', candidates]).exit_code != 0
