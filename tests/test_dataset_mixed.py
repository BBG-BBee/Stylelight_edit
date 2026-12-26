import csv
import json
import os

import numpy as np
import pytest
import torch

from skylibs import ezexr
from torch_utils.misc import WeightedInfiniteSampler
from training.dataset import HDRMixedDataset, HDRPhysicalDataset, InversionPairDataset


def _write(path, value, h=32, w=64, rgba=False):
    arr = np.full((h, w, 4 if rgba else 3), value, dtype=np.float32)
    arr[:, w // 2:, :3] *= 2
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ezexr.imwrite(path, arr)


def _tree(root, counts=dict(structured3d=4, realsee=6, real=2)):
    rows = []
    for source, n in counts.items():
        for i in range(n):
            rel = f'{source}/{i}.exr'
            _write(os.path.join(root, rel), 10.0 + i)
            rows.append(dict(relpath=rel, source=source, gain=2.0 if source != 'real' else 3.0))
    with open(os.path.join(root, 'manifest.csv'), 'wt', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['relpath', 'source', 'gain'])
        writer.writeheader()
        writer.writerows(rows)


def _dataset(root, **kwargs):
    defaults = dict(target_height=32, target_width=64, use_tilt_augment=False, yaw_augment=False, exposure_prob=0.0, xflip=False, use_labels=False)
    defaults.update(kwargs)
    return HDRMixedDataset(str(root), **defaults)


def test_items_are_files_and_xflip_doubles(tmp_path):
    _tree(str(tmp_path))
    ds = _dataset(tmp_path)
    assert len(ds) == 4 + 6 + 2
    assert len(_dataset(tmp_path, xflip=True)) == 2 * len(ds)


def test_gain_is_applied(tmp_path):
    _tree(str(tmp_path))
    ds = _dataset(tmp_path)
    img, _ = ds[0]  # structured3d 첫 항목: 값 10, 게인 2
    assert img.shape == (3, 32, 64) and img.dtype == np.float32
    assert abs(img[:, :, 0].mean() - 20.0) < 1e-4


def test_yaw_is_a_lossless_random_roll_on_every_source(tmp_path):
    _tree(str(tmp_path))
    still, ds = _dataset(tmp_path), _dataset(tmp_path, yaw_augment=True)
    for source in ('structured3d', 'realsee', 'real'):
        idx = next(i for i, e in enumerate(ds._entries) if e[1] == source)
        base = still._load_raw_image(idx)
        shifts = set()
        for _ in range(12):
            img = ds._load_raw_image(idx)
            matches = [s for s in range(64) if np.array_equal(img, np.roll(base, s, axis=2))]
            assert len(matches) == 1
            shifts.add(matches[0])
        assert len(shifts) > 4


def test_defaults_match_confirmed_plan(tmp_path):
    _tree(str(tmp_path))
    ds = HDRMixedDataset(str(tmp_path), target_height=32, target_width=64, use_labels=False)
    assert ds.yaw_augment and not ds.use_tilt_augment
    assert ds.DEFAULT_SHARES == dict(structured3d=0.46, realsee=0.46, real=0.08)


def test_exposure_only_on_real(tmp_path):
    _tree(str(tmp_path))
    ds = _dataset(tmp_path, exposure_prob=1.0, exposure_range=(0.5, 2.0))
    values = []
    for i, entry in enumerate(ds._entries):
        img = ds._load_raw_image(i)
        ratio = img[:, :, 0].mean() / (entry[2] * (10.0 + int(os.path.basename(entry[0])[:-4])))
        values.append((entry[1], ratio))
    assert all(abs(r - 1) < 1e-4 for s, r in values if s != 'real')
    reals = [r for s, r in values if s == 'real']
    assert all(0.5 <= r <= 2.0 for r in reals) and any(abs(r - 1) > 1e-3 for r in reals)


def test_sample_weights_hit_target_shares(tmp_path):
    _tree(str(tmp_path))
    ds = _dataset(tmp_path, xflip=True)
    weights = ds.get_sample_weights()
    assert weights.size == len(ds)
    sources = np.array([ds._entries[i][1] for i in ds._raw_idx])
    for source, share in ds.DEFAULT_SHARES.items():
        assert abs(weights[sources == source].sum() / weights.sum() - share) < 1e-6
    assert 'real' in ds.sampling_report()


def test_missing_source_is_an_error_unless_shares_leave_it_out(tmp_path):
    _tree(str(tmp_path), counts=dict(realsee=2, real=1))
    with pytest.raises(IOError, match='structured3d'):
        _dataset(tmp_path)
    for shares in (dict(realsee=0.9, real=0.3), dict(structured3d=0, realsee=0.9, real=0.3)):
        ds = _dataset(tmp_path, shares=shares)
        assert ds._shares == pytest.approx(dict(realsee=0.75, real=0.25))


def test_unknown_source_is_rejected(tmp_path):
    _tree(str(tmp_path), counts=dict(other=1))
    with pytest.raises(IOError):
        _dataset(tmp_path)


def test_weighted_sampler_rate_and_shards():
    weights = np.array([0.1, 0.9])
    it = iter(WeightedInfiniteSampler(weights, seed=1, chunk=1000))
    draws = np.array([next(it) for _ in range(20000)])
    assert abs((draws == 1).mean() - 0.9) < 0.01
    a = iter(WeightedInfiniteSampler(weights, rank=0, num_replicas=2, seed=1, chunk=1000))
    b = iter(WeightedInfiniteSampler(weights, rank=1, num_replicas=2, seed=1, chunk=1000))
    merged = [x for pair in zip([next(a) for _ in range(100)], [next(b) for _ in range(100)]) for x in pair]
    assert merged == list(draws[:200])


def test_tilt_keeps_shape_and_is_finite(tmp_path):
    _tree(str(tmp_path))
    ds = _dataset(tmp_path, use_tilt_augment=True, tilt_prob=1.0)
    img = ds._load_raw_image(0)
    assert img.shape == (3, 32, 64) and np.isfinite(img).all() and img.min() >= 0


def test_physical_dataset_rejects_nonfinite_and_resizes(tmp_path):
    arr = np.full((16, 32, 4), 5.0, dtype=np.float32)
    arr[0, 0, 0] = -1.0
    ezexr.imwrite(str(tmp_path / 'a.exr'), arr)
    ds = HDRPhysicalDataset(str(tmp_path), target_height=8, target_width=16, use_labels=False)
    img, _ = ds[0]
    assert img.shape == (3, 8, 16) and np.isfinite(img).all() and img.min() >= 0

    bad = arr.copy()
    bad[0, 0, 1] = np.nan
    ezexr.imwrite(str(tmp_path / 'a.exr'), bad)
    with pytest.raises(ValueError):
        ds[0]


def test_physical_dataset_split(tmp_path):
    for name in ['a', 'b', 'c']:
        _write(str(tmp_path / 'data' / f'{name}.exr'), 1.0)
    split = tmp_path / 'split.json'
    split.write_text(json.dumps(dict(train=['a.exr', 'c.exr'], val=['b.exr'])))
    assert len(HDRPhysicalDataset(str(tmp_path / 'data'), target_height=32, target_width=64, split_json=str(split), split='train', use_labels=False)) == 2
    assert len(HDRPhysicalDataset(str(tmp_path / 'data'), target_height=32, target_width=64, split_json=str(split), split='val', use_labels=False)) == 1


def _pairs(tmp_path, names):
    n = len(names)
    path = str(tmp_path / 'pairs.npz')
    np.savez(path, names=np.array(names), w=np.arange(n * 8, dtype=np.float32).reshape(n, 8), log_s=np.linspace(0, 1, n, dtype=np.float32),
             phys=np.linspace(0.1, 1, n, dtype=np.float32), struct=np.zeros(n, dtype=np.float32), yaw_px=np.array([0] + [8] * (n - 1)))
    return path


def test_pair_dataset_returns_aligned_pairs_and_masks(tmp_path):
    data = tmp_path / 'data'
    for i, name in enumerate(['a', 'b']):
        arr = np.full((32, 64, 3), 10.0 + i, dtype=np.float32)
        arr[28:] = 0  # 바닥 결손
        arr[:, 40:44] *= 3
        os.makedirs(data, exist_ok=True)
        ezexr.imwrite(str(data / f'{name}.exr'), arr)
    ds = InversionPairDataset(str(data), _pairs(tmp_path, ['a.exr', 'b.exr']), tilt_prob=0.0, target_height=32, target_width=64, use_labels=False, xflip=True)
    assert len(ds) == 4
    img_d, label, pair = ds[1]
    assert img_d.shape == (3, 32, 64) and pair['img'].shape == (3, 32, 64) and pair['w'].shape == (8,)
    assert pair['valid'].shape == (1, 32, 64) and pair['valid_d'].shape == (1, 32, 64)
    assert np.allclose(pair['img'], np.roll(np.where(np.arange(32)[None, :, None] < 28, 1, 0) * pair['img'], 0, axis=2))
    assert pair['valid'][0, 26:].sum() == 0  # 2픽셀 침식
    assert pair['valid'][0, :26].all()
    assert np.array_equal(pair['valid_d'], pair['valid'])  # 결손과 섞여 어두워진 줄은 판별자도 보지 않는다
    # xflip은 판별자용 이미지에만 적용된다.
    flipped_d, _, flipped = ds[3]
    assert np.allclose(flipped['img'], pair['img'])
    assert np.allclose(flipped_d, img_d[:, :, ::-1])
    assert np.array_equal(flipped['valid_d'], pair['valid_d'][:, :, ::-1])
    batch = torch.utils.data.default_collate([ds[0], ds[1]])
    assert batch[2]['w'].shape == (2, 8) and batch[2]['log_s'].shape == (2,)


def test_pair_dataset_tilt_only_changes_discriminator_image(tmp_path):
    data = tmp_path / 'data'
    arr = np.random.default_rng(0).uniform(1, 100, (32, 64, 3)).astype(np.float32)
    os.makedirs(data, exist_ok=True)
    ezexr.imwrite(str(data / 'a.exr'), arr)
    ds = InversionPairDataset(str(data), _pairs(tmp_path, ['a.exr']), tilt_prob=1.0, target_height=32, target_width=64, use_labels=False)
    img_d, _, pair = ds[0]
    assert np.allclose(pair['img'], arr.transpose(2, 0, 1))
    assert not np.allclose(img_d, pair['img'])


def test_pair_dataset_filters_split_and_worst(tmp_path):
    data = tmp_path / 'data'
    names = ['a.exr', 'b.exr', 'c.exr', 'd.exr']
    for name in names + ['e.exr']:
        _write(str(data / name), 1.0)
    split = tmp_path / 'split.json'
    split.write_text(json.dumps(dict(train=names[:3] + ['e.exr'], val=names[3:])))
    pairs = _pairs(tmp_path, names)
    ds = InversionPairDataset(str(data), pairs, split_json=str(split), split='train', tilt_prob=0.0, target_height=32, target_width=64, use_labels=False)
    assert len(ds) == 3  # e는 쌍이 없어 제외
    worst = InversionPairDataset(str(data), pairs, split_json=str(split), split='train', drop_worst=0.34, tilt_prob=0.0, target_height=32, target_width=64, use_labels=False)
    assert len(worst) == 2


def test_fid_real_statistics_follow_training_shares(tmp_path, monkeypatch):
    """FID의 기준 분포도 학습과 같은 소스 비중이어야 합니다."""
    from metrics import metric_utils
    _tree(str(tmp_path), counts=dict(structured3d=30, realsee=60, real=2))
    ds = _dataset(tmp_path)
    order = metric_utils.dataset_item_order(ds, 1000)
    assert order == metric_utils.dataset_item_order(ds, 1000) and max(order) < len(ds)
    counts = np.bincount(order, minlength=len(ds))
    sources = np.array([ds._entries[i][1] for i in range(len(ds))])
    for source, share in ds.DEFAULT_SHARES.items():
        assert abs(counts[sources == source].sum() / 1000 - share) < 0.01
        assert np.ptp(counts[sources == source]) <= 1  # 소스 안에서는 고르게
    assert set(metric_utils.dataset_item_order(ds, len(ds))) != set(range(len(ds)))
    assert metric_utils.dataset_item_order([0] * 5, 5) == [0, 1, 2, 3, 4]  # 가중치가 없는 데이터셋은 그대로

    seen = []
    monkeypatch.setattr(metric_utils, 'get_feature_detector', lambda **kwargs: lambda images: seen.append(len(images)) or torch.zeros(len(images), 4))
    kwargs = dict(class_name='training.dataset.HDRMixedDataset', path=str(tmp_path), target_height=32, target_width=64, use_labels=False)
    asked = []
    original = metric_utils.dataset_item_order
    monkeypatch.setattr(metric_utils, 'dataset_item_order', lambda dataset, num_items: asked.append(original(dataset, num_items)) or asked[-1])
    opts = metric_utils.MetricOptions(dataset_kwargs=kwargs, device=torch.device('cpu'), cache=False)
    metric_utils.compute_feature_stats_for_dataset(opts, 'fake', {}, data_loader_kwargs=dict(num_workers=0), capture_mean_cov=True)
    assert sum(seen) == len(ds) and len(asked[0]) == len(ds)
