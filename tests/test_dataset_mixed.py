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
    defaults = dict(target_height=32, target_width=64, use_tilt_augment=False, exposure_prob=0.0, xflip=False, use_labels=False)
    defaults.update(kwargs)
    return HDRMixedDataset(str(root), **defaults)


def test_real_expands_by_yaw_bins_and_xflip(tmp_path):
    _tree(str(tmp_path))
    ds = _dataset(tmp_path, real_yaw_bins=12)
    assert len(ds) == 4 + 6 + 2 * 12
    assert len(_dataset(tmp_path, real_yaw_bins=12, xflip=True)) == 2 * len(ds)


def test_gain_is_applied(tmp_path):
    _tree(str(tmp_path))
    ds = _dataset(tmp_path)
    img, _ = ds[0]  # structured3d 첫 항목: 값 10, 게인 2
    assert img.shape == (3, 32, 64) and img.dtype == np.float32
    assert abs(img[:, :, 0].mean() - 20.0) < 1e-4


def test_yaw_entries_roll_only_real(tmp_path):
    _tree(str(tmp_path))
    ds = _dataset(tmp_path, real_yaw_bins=4)
    real_idx = [i for i, e in enumerate(ds._entries) if e[1] == 'real' and e[0] == 'real/0.exr']
    imgs = [ds._load_raw_image(i) for i in real_idx]
    assert len(imgs) == 4
    assert np.allclose(imgs[1], np.roll(imgs[0], 16, axis=2))


def test_exposure_only_on_real(tmp_path):
    _tree(str(tmp_path))
    ds = _dataset(tmp_path, exposure_prob=1.0, exposure_range=(0.5, 2.0), real_yaw_bins=1)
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


def test_missing_source_renormalizes(tmp_path):
    _tree(str(tmp_path), counts=dict(realsee=2, real=1))
    with pytest.warns(UserWarning):
        ds = _dataset(tmp_path)
    assert abs(sum(ds._shares.values()) - 1) < 1e-9 and 'structured3d' not in ds._shares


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
    assert pair['valid'][0, 25].all() and pair['valid_d'][0, 27].all() and pair['valid_d'][0, 28:].sum() == 0
    # xflip은 판별자용 이미지에만 적용된다.
    flipped_d, _, flipped = ds[3]
    assert np.allclose(flipped['img'], pair['img'])
    assert np.allclose(flipped_d, img_d[:, :, ::-1])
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
