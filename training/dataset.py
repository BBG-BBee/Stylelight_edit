# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import os
import csv
import numpy as np
import zipfile
import PIL.Image
import json
import torch
import dnnlib
from PIL import Image
import cv2
try:
    import pyspng
except ImportError:
    pyspng = None

from skylibs.envmap import EnvironmentMap, rotation_matrix
from training.tonemapping import TonemapHDR
from utils.hdr_utils import MIN_LUMINANCE, log_domain_resize, read_hdr_cdm2
#----------------------------------------------------------------------------

class Dataset(torch.utils.data.Dataset):
    def __init__(self,
        name,                   # Name of the dataset.
        raw_shape,              # Shape of the raw image data (NCHW).
        max_size    = None,     # Artificially limit the size of the dataset. None = no limit. Applied before xflip.
        use_labels  = False,    # Enable conditioning labels? False = label dimension is zero.
        xflip       = False,    # Artificially double the size of the dataset via x-flips. Applied after max_size.
        random_seed = 0,        # Random seed to use when applying max_size.
    ):
        self._name = name
        self._raw_shape = list(raw_shape)
        self._use_labels = use_labels
        self._raw_labels = None
        self._label_shape = None

        # Apply max_size.
        self._raw_idx = np.arange(self._raw_shape[0], dtype=np.int64)
        if (max_size is not None) and (self._raw_idx.size > max_size):
            np.random.RandomState(random_seed).shuffle(self._raw_idx)
            self._raw_idx = np.sort(self._raw_idx[:max_size])

        # Apply xflip.
        self._xflip = np.zeros(self._raw_idx.size, dtype=np.uint8)
        if xflip:
            self._raw_idx = np.tile(self._raw_idx, 2)
            self._xflip = np.concatenate([self._xflip, np.ones_like(self._xflip)])

    def _get_raw_labels(self):
        if self._raw_labels is None:
            self._raw_labels = self._load_raw_labels() if self._use_labels else None
            if self._raw_labels is None:
                self._raw_labels = np.zeros([self._raw_shape[0], 0], dtype=np.float32)
            assert isinstance(self._raw_labels, np.ndarray)
            assert self._raw_labels.shape[0] == self._raw_shape[0]
            assert self._raw_labels.dtype in [np.float32, np.int64]
            if self._raw_labels.dtype == np.int64:
                assert self._raw_labels.ndim == 1
                assert np.all(self._raw_labels >= 0)
        return self._raw_labels

    def close(self): # to be overridden by subclass
        pass

    def _load_raw_image(self, raw_idx): # to be overridden by subclass
        raise NotImplementedError

    def _load_raw_labels(self): # to be overridden by subclass
        raise NotImplementedError

    def __getstate__(self):
        return dict(self.__dict__, _raw_labels=None)

    def __del__(self):
        try:
            self.close()
        except:
            pass

    def __len__(self):
        return self._raw_idx.size

    def __getitem__(self, idx):
        image = self._load_raw_image(self._raw_idx[idx])
        assert isinstance(image, np.ndarray)
        assert list(image.shape) == self.image_shape
        # assert image.dtype == np.uint8
        if self._xflip[idx]:
            assert image.ndim == 3 # CHW
            image = image[:, :, ::-1]
        return image.copy(), self.get_label(idx)

    def get_label(self, idx):
        label = self._get_raw_labels()[self._raw_idx[idx]]
        if label.dtype == np.int64:
            onehot = np.zeros(self.label_shape, dtype=np.float32)
            onehot[label] = 1
            label = onehot
        return label.copy()

    def get_details(self, idx):
        d = dnnlib.EasyDict()
        d.raw_idx = int(self._raw_idx[idx])
        d.xflip = (int(self._xflip[idx]) != 0)
        d.raw_label = self._get_raw_labels()[d.raw_idx].copy()
        return d

    @property
    def name(self):
        return self._name

    @property
    def image_shape(self):
        return list(self._raw_shape[1:])

    @property
    def num_channels(self):
        assert len(self.image_shape) == 3 # CHW
        return self.image_shape[0]

    @property
    def resolution(self):
        assert len(self.image_shape) == 3 # CHW
        # assert self.image_shape[1] == self.image_shape[2]
        return self.image_shape[1]

    @property
    def label_shape(self):
        if self._label_shape is None:
            raw_labels = self._get_raw_labels()
            if raw_labels.dtype == np.int64:
                self._label_shape = [int(np.max(raw_labels)) + 1]
            else:
                self._label_shape = raw_labels.shape[1:]
        return list(self._label_shape)

    @property
    def label_dim(self):
        assert len(self.label_shape) == 1
        return self.label_shape[0]

    @property
    def has_labels(self):
        return any(x != 0 for x in self.label_shape)

    @property
    def has_onehot_labels(self):
        return self._get_raw_labels().dtype == np.int64

#----------------------------------------------------------------------------

class ImageFolderDataset(Dataset):
    def __init__(self,
        path,                   # Path to directory or zip.
        resolution      = None, # Ensure specific resolution, None = highest available.
        **super_kwargs,         # Additional arguments for the Dataset base class.
    ):
        self._path = path
        self._zipfile = None
        self.tonemap = TonemapHDR(gamma=2.4, percentile=50, max_mapping=0.5)
        # self.tonemap = TonemapHDR(gamma=2.4, percentile=99, max_mapping=0.99)

        if os.path.isdir(self._path):
            self._type = 'dir'
            self._all_fnames = {os.path.relpath(os.path.join(root, fname), start=self._path) for root, _dirs, files in os.walk(self._path) for fname in files}
        elif self._file_ext(self._path) == '.zip':
            self._type = 'zip'
            self._all_fnames = set(self._get_zipfile().namelist())
        else:
            raise IOError('Path must point to a directory or zip')

        PIL.Image.init()
        self._image_fnames = sorted(fname for fname in self._all_fnames if (self._file_ext(fname) in PIL.Image.EXTENSION) or self._file_ext(fname) in ['.exr'])
        if len(self._image_fnames) == 0:
            raise IOError('No image files found in the specified path')

        name = os.path.splitext(os.path.basename(self._path))[0]
        raw_shape = [len(self._image_fnames)] + list(self._load_raw_image(0).shape)
        # if resolution is not None and (raw_shape[2] != resolution or raw_shape[3] != resolution):
        if resolution is not None and (raw_shape[2] != resolution and raw_shape[3] != resolution):
            raise IOError('Image files do not match the specified resolution')
        super().__init__(name=name, raw_shape=raw_shape, **super_kwargs)

    @staticmethod
    def _file_ext(fname):
        return os.path.splitext(fname)[1].lower()

    def _get_zipfile(self):
        assert self._type == 'zip'
        if self._zipfile is None:
            self._zipfile = zipfile.ZipFile(self._path)
        return self._zipfile

    def _open_file(self, fname):
        if self._type == 'dir':
            return open(os.path.join(self._path, fname), 'rb')
        if self._type == 'zip':
            return self._get_zipfile().open(fname, 'r')
        return None

    def close(self):
        try:
            if self._zipfile is not None:
                self._zipfile.close()
        finally:
            self._zipfile = None

    def __getstate__(self):
        return dict(super().__getstate__(), _zipfile=None)

    def _load_raw_image(self, raw_idx):
        fname = self._image_fnames[raw_idx]
        with self._open_file(fname) as f:
            if pyspng is not None and self._file_ext(fname) == '.png':
                image = pyspng.load(f.read())
                print('oh, no! Be carefully!')
            else: 
                e = EnvironmentMap(os.path.join(self._path, fname), 'latlong')
                image_hdr = e.data
                use_new_tonemapping = True
                if use_new_tonemapping:
                    img_ldr_, alpha, image_hdr_ = self.tonemap(image_hdr)
                    # both are processed, suppose this is the output of G.synthsis
                    img_ldr=img_ldr_*2-1
                    image_hdr = image_hdr_*2-1
                    image_hdr = np.clip(image_hdr, -1, 1e8)    
                    image = np.concatenate((img_ldr, image_hdr), axis=2)
                else:
                    gamma=2.4
                    image = np.clip(image_hdr,1e-10,1e8)

                    is_single_crop = False
                    if is_single_crop:
                        image = torch.power(image, 1 / gamma)*5.0#*255c  ######
                        image = torch.clip(image,0,1)
                    else:
                        level = [0.01,0.02,0.04]
                        aa = torch.clip(torch.pow(image/level[0], 1/gamma), 0, 1)
                        bb = torch.clip(torch.pow(image/level[1], 1/gamma), 0, 1)
                        cc = torch.clip(torch.pow(image/level[2], 1/gamma), 0, 1)
                        image = (aa+bb+cc)/3.0
                    
                    image=image*2-1
                    image = np.concatenate((image, image_hdr), axis=2)
                

        if image.ndim == 2:
            image = image[:, :, np.newaxis] # HW => HWC
        image = image.transpose(2, 0, 1) # HWC => CHW
        return image

    def _load_raw_labels(self):
        fname = 'dataset.json'
        if fname not in self._all_fnames:
            return None
        with self._open_file(fname) as f:
            labels = json.load(f)['labels']
        if labels is None:
            return None
        labels = dict(labels)
        labels = [labels[fname.replace('\\', '/')] for fname in self._image_fnames]
        labels = np.array(labels)
        labels = labels.astype({1: np.int64, 2: np.float32}[labels.ndim])
        return labels

#----------------------------------------------------------------------------


def presence_mask(image_hdr, erode=2):
    """
    바닥 결손(값 0)을 제외한 유효 픽셀 마스크 (H, W) float32.

    Laval은 파노라마 아래쪽 픽셀의 약 12%가 값 0입니다. 경계의 보간 영향을 피하려고 침식합니다.
    """
    lum = 0.2126 * image_hdr[..., 0] + 0.7152 * image_hdr[..., 1] + 0.0722 * image_hdr[..., 2]
    mask = (lum > MIN_LUMINANCE).astype(np.uint8)
    if erode > 0:
        mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=erode)
    return mask.astype(np.float32)


class HDRPhysicalDataset(Dataset):
    """
    물리적 휘도(cd/m²)를 보존하는 FP32 데이터 로더

    톤매핑 없이 선형 HDR 데이터를 직접 로드합니다. 디렉토리만 지원합니다.
    크기가 다르면 log_domain_resize로 맞춥니다. 대용량 학습 데이터는 미리 전처리해 두어야 합니다.
    """
    def __init__(self,
        path,                   # 데이터셋 디렉토리
        resolution      = None, # 목표 해상도 (target_height와 같아야 함)
        target_height   = 512,  # 목표 높이 (512x1024 Equirectangular)
        target_width    = 1024, # 목표 너비
        use_tilt_augment = False, # True: 카메라 기울기 augmentation
        tilt_prob       = 0.5,  # 기울기를 적용할 확률. 나머지는 보간 없이 두어 하이라이트를 보존한다.
        split_json      = None, # 분할 JSON 경로 ({"train": [파일명, ...], ...})
        split           = None, # 사용할 분할 이름
        **super_kwargs,
    ):
        if not os.path.isdir(path):
            raise IOError('Path must point to a directory')
        self._path = path
        self._init_augment(target_height, target_width, use_tilt_augment, tilt_prob)

        self._image_fnames = sorted(
            os.path.relpath(os.path.join(root, fname), start=path)
            for root, _dirs, files in os.walk(path) for fname in files
            if os.path.splitext(fname)[1].lower() in ['.exr', '.hdr']
        )
        if split_json is not None:
            with open(split_json, 'rt') as f:
                names = set(json.load(f)[split])
            self._image_fnames = [fname for fname in self._image_fnames if os.path.basename(fname) in names]
        self._image_fnames = self._filter_fnames(self._image_fnames)
        if len(self._image_fnames) == 0:
            raise IOError('No HDR image files (.exr, .hdr) found in the specified path')
        if resolution is not None and resolution != target_height:
            raise IOError('Image files do not match the specified resolution')

        name = os.path.splitext(os.path.basename(os.path.normpath(path)))[0]
        raw_shape = [len(self._image_fnames), 3, target_height, target_width]
        super().__init__(name=name, raw_shape=raw_shape, **super_kwargs)

    def _init_augment(self, target_height, target_width, use_tilt_augment, tilt_prob):
        self.target_height = target_height
        self.target_width = target_width
        self.use_tilt_augment = use_tilt_augment
        self.tilt_prob = tilt_prob
        self._rng_pid = None
        self._rng_state = None

    def _filter_fnames(self, fnames):
        return fnames

    def _rng(self):
        # DataLoader 워커마다 다른 스트림을 쓰도록 프로세스별로 초기화한다.
        if self._rng_pid != os.getpid():
            self._rng_pid = os.getpid()
            self._rng_state = np.random.default_rng(torch.initial_seed() % 2**32)
        return self._rng_state

    def _read_image(self, relpath):
        """(H, W, 3) FP32 선형 RGB를 읽습니다 (cd/m²). 음수는 리사이즈 전에 제거합니다."""
        image_hdr = read_hdr_cdm2(os.path.join(self._path, relpath))
        if image_hdr.shape[0] != self.target_height or image_hdr.shape[1] != self.target_width:
            image_hdr = log_domain_resize(image_hdr, self.target_height, self.target_width).astype(np.float32)
        return image_hdr

    def _load_raw_image(self, raw_idx):
        """
        물리적 휘도를 보존하는 HDR 이미지 로드

        Returns:
            image: (C, H, W) 형태의 FP32 배열, 3채널 선형 HDR (cd/m² 스케일)
        """
        image_hdr = self._read_image(self._image_fnames[raw_idx])
        if self.use_tilt_augment:
            image_hdr = self._apply_tilt_augment(image_hdr)
        return image_hdr.transpose(2, 0, 1)

    def _apply_tilt_augment(self, image_hdr):
        """
        카메라 기울기 augmentation (ERP 회전)

        손으로 찍은 입력의 흔들림에 대응하기 위한 증강이다. tilt_prob 확률로 임의 방위에서
        회전을 적용한다.

        범위:
            elevation: ±π/12   (±15° pitch)
            roll:      ±π/24   (±7.5° roll)
        """
        rng = self._rng()
        if rng.random() >= self.tilt_prob:
            return image_hdr

        image_hdr = np.roll(image_hdr, int(rng.integers(image_hdr.shape[1])), axis=1)
        el = rng.uniform(-np.pi / 12, np.pi / 12)
        ro = rng.uniform(-np.pi / 24, np.pi / 24)
        dcm = rotation_matrix(azimuth=0, elevation=el, roll=ro)

        env = EnvironmentMap(image_hdr, 'latlong')
        env.rotate("DCM", dcm)
        return np.maximum(env.data, 0.0).astype(np.float32)

    def _load_raw_labels(self):
        return None

    def get_luminance(self, image):
        """
        RGB HDR 이미지에서 휘도(Y) 채널 추출

        ITU-R BT.709 표준 사용:
        Y = 0.2126 * R + 0.7152 * G + 0.0722 * B

        Args:
            image: (3, H, W) 또는 (B, 3, H, W) 형태의 HDR 이미지

        Returns:
            luminance: (1, H, W) 또는 (B, 1, H, W) 형태의 휘도 맵
        """
        if image.ndim == 3:
            return 0.2126 * image[0:1] + 0.7152 * image[1:2] + 0.0722 * image[2:3]
        return 0.2126 * image[:, 0:1] + 0.7152 * image[:, 1:2] + 0.0722 * image[:, 2:3]


#----------------------------------------------------------------------------


class HDRMixedDataset(HDRPhysicalDataset):
    """
    Stage 1 혼합 데이터셋 (data_preprocessing/prepare_stage1.py ingest 결과)

    manifest.csv의 소스별로 목표 비중에 맞춰 뽑을 수 있도록 표본 가중치를 제공합니다.
    게인은 Laval 앵커 기준 스케일 정합용입니다. pseudo-HDR은 소스당 상수, 실사는 이미지별 값입니다.
    yaw(정수 픽셀 원형 이동)와 xflip은 전 소스에, 노출 증강은 실사 HDR에만 적용합니다.
    기울기 증강은 기본으로 끕니다. 비조건부 G가 기운 장면을 정상 분포로 배우면 천장 광원 위치가 흐려지기 때문입니다.
    """
    DEFAULT_SHARES = dict(structured3d=0.46, realsee=0.46, real=0.08)
    REAL_SOURCE = 'real'

    def __init__(self,
        path,                           # ingest 출력 디렉토리
        manifest        = 'manifest.csv',
        shares          = None,         # 소스별 목표 비중
        yaw_augment     = True,         # 이미지마다 임의 yaw. 보간 없는 원형 이동이라 휘도가 그대로다
        exposure_prob   = 0.5,          # 실사 HDR 노출 증강 확률
        exposure_range  = (0.5, 2.0),   # 실사 HDR 노출 증강 범위 (log-uniform)
        resolution      = None,
        target_height   = 512,
        target_width    = 1024,
        use_tilt_augment = False,
        tilt_prob       = 0.0,
        **super_kwargs,
    ):
        if not os.path.isdir(path):
            raise IOError('Path must point to a directory')
        manifest_path = os.path.join(path, manifest)
        if not os.path.isfile(manifest_path):
            raise IOError(f'manifest not found: {manifest_path}. Run data_preprocessing/prepare_stage1.py ingest first.')
        if resolution is not None and resolution != target_height:
            raise IOError('Image files do not match the specified resolution')

        self._path = path
        self._init_augment(target_height, target_width, use_tilt_augment, tilt_prob)
        self.yaw_augment = yaw_augment
        self.exposure_prob = exposure_prob
        self.exposure_range = exposure_range

        shares = dict(self.DEFAULT_SHARES if shares is None else shares)
        self._entries = [] # (relpath, source, gain)
        with open(manifest_path, 'rt', newline='') as f:
            for row in csv.DictReader(f):
                source = row['source']
                if source not in shares:
                    raise IOError(f'manifest에 알 수 없는 소스가 있습니다: {source}')
                self._entries.append((row['relpath'], source, float(row['gain'])))
        if len(self._entries) == 0:
            raise IOError('manifest가 비어 있습니다')

        present = {entry[1] for entry in self._entries}
        missing = sorted(source for source, share in shares.items() if share > 0 and source not in present)
        if missing:
            raise IOError(f'manifest에 없는 소스가 있습니다: {missing}. 일부러 뺐다면 --shares에 남은 소스의 비중만 적으세요.')
        total = sum(shares[source] for source in present)
        self._shares = {source: shares[source] / total for source in present}

        name = os.path.splitext(os.path.basename(os.path.normpath(path)))[0]
        raw_shape = [len(self._entries), 3, target_height, target_width]
        Dataset.__init__(self, name=name, raw_shape=raw_shape, **super_kwargs)

    def _load_raw_image(self, raw_idx):
        relpath, source, gain = self._entries[raw_idx]
        image_hdr = self._read_image(relpath) * gain
        rng = self._rng()
        if self.yaw_augment:
            image_hdr = np.roll(image_hdr, int(rng.integers(image_hdr.shape[1])), axis=1)
        if source == self.REAL_SOURCE:
            if rng.random() < self.exposure_prob:
                lo, hi = self.exposure_range
                image_hdr = image_hdr * float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        if self.use_tilt_augment:
            image_hdr = self._apply_tilt_augment(image_hdr)
        return image_hdr.astype(np.float32).transpose(2, 0, 1)

    def get_sample_weights(self):
        """self[i]마다의 표본 가중치. 소스별 합이 목표 비중이 되도록 정합니다."""
        sources = np.array([self._entries[i][1] for i in self._raw_idx])
        weights = np.zeros(len(sources), dtype=np.float64)
        for source, share in self._shares.items():
            selected = sources == source
            if selected.any():
                weights[selected] = share / selected.sum()
        return weights

    def sampling_report(self, num_draws=100000):
        """모의 추출로 확인한 소스별 비중과 항목 수를 문자열로 반환합니다."""
        weights = self.get_sample_weights()
        draws = np.random.default_rng(0).choice(weights.size, size=num_draws, p=weights / weights.sum())
        sources = np.array([self._entries[i][1] for i in self._raw_idx])
        return ', '.join(f'{source} {(sources[draws] == source).mean():.3f} ({(sources == source).sum()} items)' for source in sorted(self._shares))


#----------------------------------------------------------------------------


class InversionPairDataset(HDRPhysicalDataset):
    """
    Stage 2 학습용 데이터셋: 이미지와 사전 계산한 Inversion 결과(pairs.npz)를 짝지어 공급합니다.

    __getitem__은 (img_d, label, dict(w, log_s, img, valid, valid_d))를 반환합니다.
    - img, valid: L_phys용. yaw_px만 적용하고 틸트와 반전은 적용하지 않습니다.
    - img_d, valid_d: 판별자용. xflip을 적용합니다. tilt_prob > 0이면 틸트도 적용합니다.
      Stage 1을 틸트로 학습했을 때만 켭니다. 그때는 G가 기울어진 장면도 생성하므로 판별자가
      기울기로 가짜를 구분하지 못하게 해야 합니다.
    - valid와 valid_d는 바닥 결손을 제외하고 2픽셀 침식한 마스크입니다. 결손과 맞닿은 줄은 축소할 때 0과 섞여 거의
      검으므로, 침식하지 않으면 판별자가 그 줄만 보고 진짜와 가짜를 구분할 수 있습니다.
    """
    def __init__(self,
        path,
        pairs,                  # precompute_inversion.py 결과 (pairs.npz)
        split_json  = None,
        split       = 'train',
        drop_worst  = 0.0,      # L_phys가 큰 쌍을 이 비율만큼 제외
        tilt_prob   = 0.0,
        exposure_align = True,  # False면 log_s를 0으로 공급 (G가 절대 휘도를 직접 출력)
        **super_kwargs,
    ):
        data = np.load(pairs)
        self._pair_index = {str(name): i for i, name in enumerate(data['names'])}
        self._pair_w = data['w'].astype(np.float32)
        self._pair_log_s = data['log_s'].astype(np.float32) if exposure_align else np.zeros(len(data['names']), dtype=np.float32)
        self._pair_phys = data['phys'].astype(np.float32)
        self._pair_yaw = data['yaw_px'].astype(np.int64)
        self._drop_worst = drop_worst
        super().__init__(path, split_json=split_json, split=split, use_tilt_augment=(tilt_prob > 0), tilt_prob=tilt_prob, **super_kwargs)

    def _filter_fnames(self, fnames):
        fnames = [fname for fname in fnames if os.path.basename(fname) in self._pair_index]
        if self._drop_worst > 0 and len(fnames) > 0:
            phys = np.array([self._pair_phys[self._pair_index[os.path.basename(fname)]] for fname in fnames])
            keep = phys <= np.quantile(phys, 1 - self._drop_worst)
            fnames = [fname for fname, flag in zip(fnames, keep) if flag]
        return fnames

    def __getitem__(self, idx):
        fname = self._image_fnames[self._raw_idx[idx]]
        k = self._pair_index[os.path.basename(fname)]

        img = self._read_image(fname)
        if self._pair_yaw[k] != 0:
            img = np.roll(img, int(self._pair_yaw[k]), axis=1)
        valid = presence_mask(img)

        stack = np.concatenate([img, valid[..., None]], axis=2)
        if self._xflip[idx]:
            stack = stack[:, ::-1].copy()
        if self.use_tilt_augment:
            stack = self._apply_tilt_augment(stack)
        img_d = stack[..., :3].transpose(2, 0, 1).copy()
        valid_d = (stack[..., 3:] >= 0.999).astype(np.float32).transpose(2, 0, 1)

        pair = dict(w=self._pair_w[k].copy(), log_s=self._pair_log_s[k].copy(), img=img.transpose(2, 0, 1).copy(), valid=valid[None], valid_d=valid_d)
        return img_d, self.get_label(idx), pair


#----------------------------------------------------------------------------
