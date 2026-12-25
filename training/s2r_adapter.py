"""
S2R-Adapter (Sim-to-Real Adapter)

S2R-HDR 논문의 어댑터 구조를 StyleGAN2 기반 Stylelight에 적용합니다.

핵심 구조:
- 공유 브랜치 (Shared Branch): 원본 레이어 (동결, Stage 1 지식 보존)
- 전송 브랜치 1 (Transfer Branch 1): 작은 rank r1
- 전송 브랜치 2 (Transfer Branch 2): 큰 rank r2

출력 공식:
    h = original(x) + adapter_up1(adapter_down1(x)) * scale1
                    + adapter_up2(adapter_down2(x)) * scale2

scale1, scale2는 전송 브랜치의 계수입니다. 공유 브랜치에는 계수가 없습니다.
학습 시 고정하거나 함께 학습할 수 있고, TTA에서는 불확실성에 따라 조절합니다.

참조: S2R-HDR/models/SCTNet.py - InjectedLinear
"""

import copy
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn


class S2RAdapterFullyConnected(nn.Module):
    """
    StyleGAN2 FullyConnectedLayer용 S2R-Adapter.

    원본 레이어를 유지하면서 전송 브랜치의 출력을 더합니다. rank는 입출력 차원으로 제한됩니다.

    Args:
        original_layer: 원본 FullyConnectedLayer
        r1: 전송 브랜치 1의 rank (기본값: 1)
        r2: 전송 브랜치 2의 rank (기본값: 128)
        init_scale1: scale1 초기값 (기본값: 1.0)
        init_scale2: scale2 초기값 (기본값: 1.0)
    """

    def __init__(
        self,
        original_layer,  # FullyConnectedLayer
        r1: int = 1,
        r2: int = 128,
        init_scale1: float = 1.0,
        init_scale2: float = 1.0,
    ):
        super().__init__()

        # 원본 레이어 저장 및 동결
        self.original = original_layer
        for param in self.original.parameters():
            param.requires_grad = False

        # FullyConnectedLayer: weight shape is [out_features, in_features]
        out_features, in_features = original_layer.weight.shape
        self.in_features = in_features
        self.out_features = out_features
        self.r1 = min(r1, in_features, out_features)
        self.r2 = min(r2, in_features, out_features)

        # 전송 브랜치 (S2R-HDR 논문 초기화: down은 normal(std=1/r^2), up은 zeros)
        self.adapter_down1 = nn.Linear(in_features, self.r1, bias=False)
        self.adapter_up1 = nn.Linear(self.r1, out_features, bias=False)
        nn.init.normal_(self.adapter_down1.weight, std=1.0 / (self.r1 ** 2))
        nn.init.zeros_(self.adapter_up1.weight)

        self.adapter_down2 = nn.Linear(in_features, self.r2, bias=False)
        self.adapter_up2 = nn.Linear(self.r2, out_features, bias=False)
        nn.init.normal_(self.adapter_down2.weight, std=1.0 / (self.r2 ** 2))
        nn.init.zeros_(self.adapter_up2.weight)

        # 스케일 파라미터. learn_scales가 True일 때만 옵티마이저에 들어갑니다.
        self.scale1 = nn.Parameter(torch.tensor(float(init_scale1)), requires_grad=False)
        self.scale2 = nn.Parameter(torch.tensor(float(init_scale2)), requires_grad=False)
        self.learn_scales = False

    def set_scales(self, scale1: float, scale2: float):
        """스케일 값 수동 설정"""
        with torch.no_grad():
            self.scale1.fill_(scale1)
            self.scale2.fill_(scale2)

    def get_scales(self) -> Tuple[float, float]:
        """현재 스케일 값 반환"""
        return self.scale1.item(), self.scale2.item()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.original(x)
                + self.adapter_up1(self.adapter_down1(x)) * self.scale1
                + self.adapter_up2(self.adapter_down2(x)) * self.scale2)

    def get_adapter_parameters(self) -> List[nn.Parameter]:
        """어댑터 파라미터만 반환 (옵티마이저용)"""
        params = []
        params.extend(self.adapter_down1.parameters())
        params.extend(self.adapter_up1.parameters())
        params.extend(self.adapter_down2.parameters())
        params.extend(self.adapter_up2.parameters())
        if self.learn_scales:
            params.extend([self.scale1, self.scale2])
        return params

    def merge_weights(self):
        """어댑터를 원본 가중치에 병합한 FullyConnectedLayer를 반환합니다. 선형 활성화에서 출력이 같습니다."""
        assert self.original.activation == 'linear', 'merge_weights는 선형 레이어만 지원합니다'
        merged = copy.deepcopy(self.original)
        with torch.no_grad():
            delta = (self.scale1 * (self.adapter_up1.weight @ self.adapter_down1.weight)
                     + self.scale2 * (self.adapter_up2.weight @ self.adapter_down2.weight))
            merged.weight.add_(delta / merged.weight_gain)
        return merged

    def extra_repr(self) -> str:
        s1, s2 = self.get_scales()
        return (f'in_features={self.in_features}, out_features={self.out_features}, '
                f'r1={self.r1}, r2={self.r2}, scale1={s1:.4f}, scale2={s2:.4f}')


def _adapters(generator: nn.Module) -> List[S2RAdapterFullyConnected]:
    return [module for module in generator.modules() if isinstance(module, S2RAdapterFullyConnected)]


# ============================================================================
# Helper Functions
# ============================================================================

def apply_s2r_adapter_to_generator(
    generator: nn.Module,
    r1: int = 1,
    r2: int = 128,
    target_modules: Optional[List[str]] = None,
    exclude_modules: Optional[List[str]] = None,
    init_scale1: float = 1.0,
    init_scale2: float = 1.0,
) -> Tuple[nn.Module, Dict[str, List[nn.Parameter]]]:
    """
    Generator에 S2R-Adapter 적용

    Args:
        generator: StyleGAN2 Generator
        r1: 전송 브랜치 1의 rank
        r2: 전송 브랜치 2의 rank
        target_modules: 적용 대상 모듈 이름 패턴 (기본값: ['affine'])
        exclude_modules: 제외 모듈 이름 패턴
        init_scale1, init_scale2: 스케일 초기값

    Returns:
        generator: S2R-Adapter가 적용된 Generator
        adapter_params: 어댑터 파라미터 딕셔너리
    """
    if _adapters(generator):
        raise ValueError('이미 S2R-Adapter가 적용된 Generator입니다. Stage 2 체크포인트를 Stage 1 입력으로 쓰지 마세요.')
    target_modules = ['affine'] if target_modules is None else target_modules
    exclude_modules = [] if exclude_modules is None else exclude_modules

    # 대상 모듈 탐색 (FullyConnectedLayer는 weight와 activation 속성으로 판별)
    modules_to_replace = []
    for name, module in generator.named_modules():
        is_target = any(target in name for target in target_modules)
        is_excluded = any(exclude in name for exclude in exclude_modules)
        if is_target and not is_excluded and hasattr(module, 'weight') and hasattr(module, 'activation'):
            modules_to_replace.append((name, module))
    if not modules_to_replace:
        raise ValueError(f'어댑터를 적용할 레이어를 찾지 못했습니다: {target_modules}')

    # S2R-Adapter로 교체
    adapter_params = {}
    named = dict(generator.named_modules())
    for name, module in modules_to_replace:
        parent_name, attr_name = name.rsplit('.', 1) if '.' in name else ('', name)
        adapter_layer = S2RAdapterFullyConnected(module, r1=r1, r2=r2, init_scale1=init_scale1, init_scale2=init_scale2)
        setattr(named[parent_name], attr_name, adapter_layer)
        adapter_params[name] = adapter_layer.get_adapter_parameters()

    print(f"[S2R-Adapter] Applied to {len(modules_to_replace)} modules (r1={r1}, r2={r2})")

    return generator, adapter_params


def get_s2r_adapter_parameters(generator: nn.Module) -> List[nn.Parameter]:
    """Generator에서 S2R-Adapter 파라미터만 추출합니다."""
    params = []
    for module in _adapters(generator):
        params.extend(module.get_adapter_parameters())
    return params


def freeze_non_adapter_parameters(generator: nn.Module) -> None:
    """S2R-Adapter 파라미터를 제외한 모든 파라미터를 동결합니다."""
    adapter_param_ids = {id(param) for param in get_s2r_adapter_parameters(generator)}
    frozen_count = 0
    for param in generator.parameters():
        if id(param) not in adapter_param_ids:
            param.requires_grad = False
            frozen_count += 1
    print(f"[S2R-Adapter] Frozen {frozen_count} non-adapter parameters")


def set_adapter_scales(generator: nn.Module, scale1: float, scale2: float) -> None:
    """모든 S2R-Adapter 레이어의 스케일을 설정합니다."""
    for module in _adapters(generator):
        module.set_scales(scale1, scale2)


def get_adapter_scales(generator: nn.Module) -> List[Tuple[str, float, float]]:
    """모든 S2R-Adapter 레이어의 스케일 값을 [(module_name, scale1, scale2), ...]로 반환합니다."""
    scales = []
    for name, module in generator.named_modules():
        if isinstance(module, S2RAdapterFullyConnected):
            scales.append((name, *module.get_scales()))
    return scales


def merge_adapter_weights(generator: nn.Module) -> nn.Module:
    """
    모든 S2R-Adapter를 원본 레이어에 병합한 복사본을 반환합니다 (추론 최적화).

    TTA에는 미병합 구조가 필요하므로 체크포인트는 미병합 상태로 저장합니다.
    """
    merged = copy.deepcopy(generator)
    named = dict(merged.named_modules())
    count = 0
    for name, module in list(named.items()):
        if isinstance(module, S2RAdapterFullyConnected):
            parent_name, attr_name = name.rsplit('.', 1) if '.' in name else ('', name)
            setattr(named[parent_name], attr_name, module.merge_weights())
            count += 1
    print(f"[S2R-Adapter] Merged {count} layers")
    return merged


def count_s2r_adapter_parameters(generator: nn.Module) -> Tuple[int, int, int]:
    """
    S2R-Adapter 파라미터 수를 계산합니다.

    Returns:
        adapter_params: 어댑터 파라미터 수
        total_params: 전체 파라미터 수
        trainable_params: 학습 가능한 파라미터 수
    """
    adapter_params = sum(param.numel() for param in get_s2r_adapter_parameters(generator))
    total_params = sum(p.numel() for p in generator.parameters())
    trainable_params = sum(p.numel() for p in generator.parameters() if p.requires_grad)
    return adapter_params, total_params, trainable_params


def make_scales_learnable(generator: nn.Module) -> List[nn.Parameter]:
    """스케일을 어댑터 파라미터에 포함시켜 학습 가능하게 합니다."""
    scale_params = []
    for module in _adapters(generator):
        module.learn_scales = True
        scale_params.extend([module.scale1, module.scale2])
    print(f"[S2R-Adapter] Made {len(scale_params)} scale parameters learnable")
    return scale_params


# ============================================================================
# TTA: Uncertainty Calculation and Adaptive Scale
# ============================================================================

def compute_uncertainty_from_outputs(
    outputs: List[torch.Tensor],
    weight: Optional[torch.Tensor] = None,
    uncertainty_scale: float = 1.0,
    max_uncertainty: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    TTA 출력들의 분산으로 불확실성을 계산합니다.

    outputs는 값 규모가 일정한 도메인(training.tonemapping.hdr_to_log_domain)이어야 합니다.
    cd/m² 값을 그대로 넣으면 분산이 수만 단위가 되어 항상 포화됩니다.

    Args:
        outputs: 출력 리스트, 각 (B, C, H, W)
        weight: (B, 1, H, W) 평균 가중치 (예: 입력 밖 영역의 sinθ). None이면 균일.
        uncertainty_scale: 불확실성 스케일링 계수
        max_uncertainty: 클램프 상한

    Returns:
        uncertainty: 스칼라 불확실성 값
        variance_map: 픽셀별 분산 맵 (B, C, H, W)
    """
    variance_map = torch.var(torch.stack(outputs, dim=0), dim=0)
    if weight is None:
        mean_variance = variance_map.mean()
    else:
        mean_variance = (variance_map.mean(dim=1, keepdim=True) * weight).sum() / weight.sum().clamp(min=1e-8)
    return (mean_variance * uncertainty_scale).clamp(0, max_uncertainty), variance_map


def adaptive_scale_from_uncertainty(
    uncertainty: Union[torch.Tensor, float],
    base_scale1: float = 1.0,
    base_scale2: float = 1.0,
) -> Tuple[float, float]:
    """
    불확실성 기반 동적 스케일: scale1 = base1 × (1 - U), scale2 = base2 × (1 + U)

    S2R-HDR 원본 공식 (train_adapter_without_gt.py):
        set_scale(model, 1 - uncertainty, 1 + uncertainty)
    """
    U = uncertainty.item() if isinstance(uncertainty, torch.Tensor) else float(uncertainty)
    return base_scale1 * (1.0 - U), base_scale2 * (1.0 + U)


def apply_adaptive_scales(generator: nn.Module, uncertainty: Union[torch.Tensor, float]) -> List[Tuple[float, float]]:
    """각 어댑터의 현재 스케일(학습된 값)에 불확실성 조절을 적용합니다."""
    applied = []
    for module in _adapters(generator):
        scales = adaptive_scale_from_uncertainty(uncertainty, *module.get_scales())
        module.set_scales(*scales)
        applied.append(scales)
    return applied
