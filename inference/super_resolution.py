"""
HDR 초해상도 모듈

512x512 HDR 이미지를 1024x1024로 업스케일합니다.

SwinIR는 8비트 LDR로 학습된 모델이므로 HDR을 로그 도메인에서 [0, 1]로 줄여 넣고,
출력을 되돌린 뒤 에너지 역투영으로 저해상도 픽셀마다 선형 휘도 합을 입력과 맞춥니다.

SwinIR 논문: "SwinIR: Image Restoration Using Swin Transformer"
https://arxiv.org/abs/2108.10257

가중치: https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth

사용법:
    from inference.super_resolution import HDRUpscaler

    upscaler = HDRUpscaler(mode='swinir', model_path='001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth')
    hr_image = upscaler(lr_image)  # (B, 3, 512, 512) -> (B, 3, 1024, 1024)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HDRUpscaler(nn.Module):
    """
    HDR 초해상도

    Args:
        scale: 업스케일 배율 (기본값: 2)
        mode: 'swinir' (가중치 필수), 'bicubic', 'none'. 가중치가 없으면 대체하지 않고 오류를 냅니다.
        model_path: SwinIR 가중치 경로
        device: 디바이스
    """

    def __init__(self, scale: int = 2, mode: str = 'swinir', model_path: str = None, device: str = 'cuda', window_size: int = 8):
        super().__init__()
        if mode not in ('swinir', 'bicubic', 'none'):
            raise ValueError(f'지원하지 않는 초해상도 방식입니다: {mode}')
        self.scale = scale
        self.mode = mode
        self.window_size = window_size
        self.swinir = None
        if mode == 'swinir':
            if model_path is None:
                raise ValueError('SwinIR에는 가중치 경로가 필요합니다. 쓰지 않으려면 mode를 bicubic이나 none으로 지정하세요.')
            self.swinir = self._load_swinir(model_path, device)

    def _load_swinir(self, model_path: str, device: str) -> nn.Module:
        from inference.network_swinir import SwinIR

        model = SwinIR(
            upscale=self.scale,
            in_chans=3,
            img_size=64,
            window_size=self.window_size,
            img_range=1.,
            depths=[6, 6, 6, 6, 6, 6],
            embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6],
            mlp_ratio=2,
            upsampler='pixelshuffle',
            resi_connection='1conv'
        )
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['params'] if 'params' in checkpoint else checkpoint)
        print(f'SwinIR 모델 로드 완료: {model_path}')
        return model.to(device).eval().requires_grad_(False)

    def _upscale_normalized(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[2:]
        if self.swinir is None:
            return F.interpolate(x, scale_factor=self.scale, mode='bicubic', align_corners=False)
        pad_h = (self.window_size - H % self.window_size) % self.window_size
        pad_w = (self.window_size - W % self.window_size) % self.window_size
        padded = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect') if pad_h or pad_w else x
        return self.swinir(padded)[..., :H * self.scale, :W * self.scale]

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Args:
            image: 입력 HDR 이미지 (B, 3, H, W), cd/m²

        Returns:
            upscaled: 업스케일된 HDR 이미지 (B, 3, H*scale, W*scale), 음수 없음
        """
        if self.mode == 'none':
            return image

        image = image.clamp(min=0)
        peak = image.flatten(1).max(dim=1).values.clamp(min=1.0).view(-1, 1, 1, 1)
        log_peak = torch.log1p(peak)
        with torch.no_grad():
            upscaled = self._upscale_normalized(torch.log1p(image) / log_peak).clamp(0, 1)
        upscaled = torch.expm1(upscaled * log_peak)
        return energy_backprojection(upscaled, image, self.scale)


def energy_backprojection(upscaled: torch.Tensor, image: torch.Tensor, scale: int) -> torch.Tensor:
    """저해상도 픽셀마다 평균 선형 값이 입력과 같아지도록 업스케일 결과의 배율을 맞춥니다."""
    block_mean = F.avg_pool2d(upscaled, scale)
    ratio = image / block_mean.clamp(min=1e-6)
    result = upscaled * F.interpolate(ratio, scale_factor=scale, mode='nearest')
    empty = F.interpolate((block_mean <= 1e-6).to(image.dtype), scale_factor=scale, mode='nearest')
    return result * (1 - empty) + F.interpolate(image, scale_factor=scale, mode='nearest') * empty


def verify_luminance_preservation(lr_image: torch.Tensor, hr_image: torch.Tensor, tolerance: float = 0.05) -> dict:
    """
    휘도 보존 검증

    Args:
        lr_image: 저해상도 입력
        hr_image: 고해상도 출력
        tolerance: 허용 오차 비율

    Returns:
        metrics: {
            'energy_error': 전체 평균 휘도의 상대 오차,
            'block_error_p99': 휘도 1 cd/m² 초과 픽셀에서 블록 평균 상대 오차의 p99,
            'preserved': 두 값이 모두 허용 오차 안이면 True
        }
    """
    scale = hr_image.shape[2] // lr_image.shape[2]
    def luminance(x):
        return 0.2126 * x[:, 0] + 0.7152 * x[:, 1] + 0.0722 * x[:, 2]
    lr_lum = luminance(lr_image)
    hr_lum = luminance(F.avg_pool2d(hr_image, scale))
    energy_error = (torch.abs(hr_lum.mean() - lr_lum.mean()) / lr_lum.mean().clamp(min=1e-6)).item()
    bright = lr_lum > 1.0
    block_error = 0.0
    if bright.any():
        block_error = torch.quantile((torch.abs(hr_lum - lr_lum) / lr_lum.clamp(min=1e-6))[bright][::4], 0.99).item()
    return dict(energy_error=energy_error, block_error_p99=block_error, preserved=energy_error < tolerance and block_error < tolerance)
