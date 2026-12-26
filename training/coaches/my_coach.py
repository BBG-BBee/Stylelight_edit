"""
HDR GAN Inversion Coach

NFoV HDR 입력으로 풀 파노라마를 생성하는 추론의 얇은 진입점입니다.
inversion, 튜닝, 저장은 모두 inference.validation_pipeline.ValidationPipeline이 처리합니다.
"""

import os

import numpy as np
import torch

from PTI_utils import paths_config
from inference.tta import default_tta_augmentations, run_tta
from inference.validation_pipeline import ValidationPipeline, image_vfov
from skylibs import ezexr
from utils.hdr_utils import nfov_to_erp, read_hdr_cdm2


class MyCoach:

    def __init__(self, data_loader, use_wandb=False, vfov=None, device=None, focal_mm=23.0):
        """vfov를 주지 않으면 이미지마다 비율과 focal_mm(풀프레임 환산)으로 수직 화각을 계산합니다."""
        self.data_loader = data_loader
        self.vfov = vfov
        self.focal_mm = focal_mm
        self.device = device if device is not None else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.pipeline = ValidationPipeline.from_checkpoint(paths_config.stylegan2_ada_ffhq, sr='none', device=self.device)
        os.makedirs(paths_config.checkpoints_dir, exist_ok=True)

    def _read(self, image_name):
        image = read_hdr_cdm2(image_name)
        return image, self.vfov if self.vfov is not None else image_vfov(image, self.focal_mm)

    def train(self):
        """각 NFoV HDR 이미지에 대해 파노라마를 생성해 EXR로 저장합니다."""
        for image_name in self.data_loader:
            name = os.path.splitext(os.path.basename(image_name))[0]
            image, vfov = self._read(image_name)
            result = self.pipeline.estimate_from_nfov(image, vfov=vfov)
            panorama = result['panorama'][0].permute(1, 2, 0).cpu().numpy()
            ezexr.imwrite(f'{paths_config.checkpoints_dir}/{name}_test.exr', panorama.astype(np.float32), pixeltype='FLOAT')

    def train_with_tta(self, use_tta=True, adaptive_scale=True, num_augmentations=5):
        """
        TTA로 파노라마를 생성합니다. Laval로 파인튜닝한 모델의 Laval 유사 입력에는 필요하지 않습니다.

        Returns:
            results: 이미지별 dict(name, uncertainty, scale1, scale2). use_tta=False면 train()과 같습니다.
        """
        if not use_tta:
            self.train()
            return []
        results = []
        G = self.pipeline.G
        for image_name in self.data_loader:
            name = os.path.splitext(os.path.basename(image_name))[0]
            image, vfov = self._read(image_name)
            pano, mask = nfov_to_erp(image, vfov=vfov, erp_h=G.img_resolution)
            target = torch.from_numpy(pano.transpose(2, 0, 1)[None].copy()).to(self.device)
            mask = torch.from_numpy(mask[None, None].astype(np.float32)).to(self.device)
            result = run_tta(G, target, mask, augmentations=default_tta_augmentations()[:num_augmentations], adaptive_scale=adaptive_scale, device=self.device)
            panorama = result['panorama'][0].permute(1, 2, 0).cpu().numpy()
            ezexr.imwrite(f'{paths_config.checkpoints_dir}/{name}_tta.exr', panorama.astype(np.float32), pixeltype='FLOAT')
            results.append(dict(name=name, uncertainty=result['uncertainty'], scale1=result['scale1'], scale2=result['scale2']))
            print(f"[TTA] {name}: U={result['uncertainty']:.4f}, scale1={result['scale1']:.3f}, scale2={result['scale2']:.3f}")
        return results
