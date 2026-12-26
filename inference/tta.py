"""
Test-Time Adaptation (기본 OFF)

학습에 쓰지 않은 새 도메인을 추론할 때만 선택적으로 사용합니다. Laval로 파인튜닝한 모델의
Laval 유사 입력에는 필요하지 않습니다.

흐름:
    1. 입력에 증강을 적용해 각각 inversion하고 파노라마를 역변환합니다.
    2. 입력 밖 영역의 log 도메인 분산으로 불확실성 U를 구합니다.
    3. 각 어댑터의 스케일을 학습값 × (1 ∓ U)로 조절합니다.
    4. 임시 정답(입력 영역은 실측, 나머지는 teacher 출력)에 맞춰 어댑터만 파인튜닝합니다.

이미지마다 Generator 복사본을 쓰므로 조절과 튜닝은 그 이미지에만 적용됩니다.

참조: S2R-HDR/train_adapter_without_gt.py
"""

import copy

import numpy as np
import torch

from training.projectors import w_projector
from training.s2r_adapter import (
    apply_adaptive_scales,
    compute_uncertainty_from_outputs,
    get_adapter_scales,
    get_s2r_adapter_parameters,
)
from training.tonemapping import hdr_to_log_domain
from training.tta_augment import FlipAug, IdentityAug, PermAug, WBAug


def default_tta_augmentations():
    """Identity, 좌우 반전, 화이트밸런스 2종, 채널 순열. 노출 증강은 노출 정렬이 상쇄하므로 뺍니다."""
    return [IdentityAug(), FlipAug(), WBAug([1.1, 1.0, 0.9]), WBAug([0.9, 1.0, 1.1]), PermAug([2, 1, 0])]


def run_tta(G, target, mask, *, augmentations=None, inv_steps=200, tune_steps=100, tune_lr=1e-3,
            uncertainty_scale=1.0, adaptive_scale=True, lambda_struct=1.0, w_radius=1.0, w_stats=None, device):
    """
    Args:
        G: S2R-Adapter가 적용된 Generator (변경되지 않음)
        target: (B, 3, H, W) ERP에 배치한 입력 (cd/m²)
        mask: (B, 1, H, W) 입력 영역
        augmentations: 증강 목록. IdentityAug가 있어야 합니다.

    Returns:
        dict(generator, w, log_s, panorama, uncertainty, scale1, scale2)
    """
    if not get_s2r_adapter_parameters(G):
        raise ValueError('TTA에는 S2R-Adapter가 적용된 Generator가 필요합니다.')
    augmentations = default_tta_augmentations() if augmentations is None else augmentations
    if not any(isinstance(aug, IdentityAug) for aug in augmentations):
        raise ValueError('augmentations에 IdentityAug가 있어야 합니다.')
    w_stats = w_stats if w_stats is not None else w_projector.compute_w_stats(G, device)

    outputs = []
    identity = None
    teacher = None
    for aug in augmentations:
        aug_mask = aug.transform(mask) if isinstance(aug, FlipAug) else mask
        result = w_projector.project(G, aug.transform(target), aug_mask, num_steps=inv_steps, w_stats=w_stats, lambda_struct=lambda_struct, struct_crop=True, w_radius=w_radius, device=device)
        with torch.no_grad():
            pano = G.synthesis(result.w.repeat([1, G.num_ws, 1]), noise_mode='const') * torch.exp(result.log_s).view(-1, 1, 1, 1)
        outputs.append(hdr_to_log_domain(aug.transform_back(pano)))
        if isinstance(aug, IdentityAug):
            identity, teacher = result, pano

    H = mask.shape[2]
    sin_theta = torch.sin((torch.arange(H, device=device, dtype=torch.float32) + 0.5) / H * np.pi).view(1, 1, H, 1)
    uncertainty, _variance = compute_uncertainty_from_outputs(outputs, weight=(1 - mask) * sin_theta, uncertainty_scale=uncertainty_scale)

    G_tta = copy.deepcopy(G)
    if adaptive_scale:
        apply_adaptive_scales(G_tta, uncertainty)
    scales = get_adapter_scales(G_tta)
    w_projector.tune_generator(G_tta, identity.w, identity.log_s, target, mask, teacher=teacher, mode='adapter',
                               num_steps=tune_steps, lr=tune_lr, lambda_struct=lambda_struct, device=device)
    with torch.no_grad():
        panorama = G_tta.synthesis(identity.w.repeat([1, G.num_ws, 1]), noise_mode='const') * torch.exp(identity.log_s).view(-1, 1, 1, 1)
    return dict(generator=G_tta, w=identity.w, log_s=identity.log_s, panorama=panorama, uncertainty=uncertainty.item(),
                scale1=float(np.mean([s[1] for s in scales])), scale2=float(np.mean([s[2] for s in scales])))
