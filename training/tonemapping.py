import math

import numpy as np
import torch


class TonemapHDR(object):
    """
        Tonemap HDR image globally. First, we find alpha that maps the (max(numpy_img) * percentile) to max_mapping.
        Then, we calculate I_out = alpha * I_in ^ (1/gamma)
        input : nd.array batch of images : [H, W, C]
        output : nd.array batch of images : [H, W, C]
    """

    def __init__(self, gamma=2.4, percentile=50, max_mapping=0.5):
        self.gamma = gamma
        self.percentile = percentile
        self.max_mapping = max_mapping  # the value to which alpha will map the (max(numpy_img) * percentile) to

    def __call__(self, numpy_img, clip=True, alpha=None, gamma=True):
        if gamma:
            power_numpy_img = np.power(numpy_img, 1 / self.gamma)
        else:
            power_numpy_img = numpy_img
        non_zero = power_numpy_img > 0
        if non_zero.any():
            r_percentile = np.percentile(power_numpy_img[non_zero], self.percentile)
        else:
            r_percentile = np.percentile(power_numpy_img, self.percentile)
        if alpha is None:
            alpha = self.max_mapping / (r_percentile + 1e-10)
        tonemapped_img = np.multiply(alpha, power_numpy_img)

        if clip:
            tonemapped_img_clip = np.clip(tonemapped_img, 0, 1)

        return tonemapped_img_clip.astype('float32'), alpha, tonemapped_img


#----------------------------------------------------------------------------
# 학습과 평가에서 HDR(cd/m²)을 다른 도메인으로 옮길 때 쓰는 변환.
# 입력은 모두 (B, 3, H, W) 텐서이다.

D_DOMAIN_REF = 1e4  # 판별자 도메인에서 +1에 대응하는 휘도 (cd/m²)


def hdr_to_log_domain(hdr):
    """판별자 입력 도메인 T(L). 0 → -1, 1e4 cd/m² → 1, 1e5 cd/m² → 약 1.5."""
    return torch.log1p(hdr.clamp(min=0)) / math.log1p(D_DOMAIN_REF) * 2 - 1


def exposure_normalize(hdr, valid=None, key=0.18, eps=0.01, reference=None):
    """
    이미지별 로그 평균 휘도를 key로 맞춘다. 배율은 detach되어 gradient에 영향이 없다.

    reference를 주면 그 이미지로 구한 배율을 쓴다. 두 이미지를 같은 배율로 비교할 때 사용한다.
    """
    source = hdr if reference is None else reference
    lum = 0.2126 * source[:, 0:1] + 0.7152 * source[:, 1:2] + 0.0722 * source[:, 2:3]
    log_lum = torch.log(lum.clamp(min=0) + eps)
    if valid is None:
        log_mean = log_lum.mean(dim=[1, 2, 3], keepdim=True)
    else:
        log_mean = (log_lum * valid).sum(dim=[1, 2, 3], keepdim=True) / valid.sum(dim=[1, 2, 3], keepdim=True).clamp(min=1)
    return hdr * (key / torch.exp(log_mean)).detach()


def tonemap_ldr(hdr, valid=None, gamma=2.2, reference=None):
    """이미지별 노출을 정규화한 뒤 x/(1+x), 감마로 압축해 [0, 1] 범위로 만든다."""
    x = exposure_normalize(hdr.clamp(min=0), valid=valid, reference=reference)
    return (x / (1 + x)).clamp(min=1e-6) ** (1.0 / gamma)


def hdr_to_uint8(hdr, valid=None):
    """스냅샷과 FID용 8비트 변환. real과 fake에 같은 곡선을 적용한다."""
    return (tonemap_ldr(hdr, valid=valid) * 255).round().clamp(0, 255).to(torch.uint8)
