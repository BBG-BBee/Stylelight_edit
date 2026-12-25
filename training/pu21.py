"""
PU21 (Perceptually Uniform encoding for 2021)

물리적 휘도를 지각적으로 균일한 값으로 변환하는 인코딩입니다.

참고:
- Mantiuk & Azimi, "PU21: A novel perceptually uniform encoding for adapting
  existing quality metrics for HDR" (2021)
- 공식 구현: https://github.com/gfxdisp/pu21 (banding_glare 계수 사용)

공식 입력 범위는 [0.005, 10000] cd/m²입니다. Laval은 절반 이상의 이미지에서 최대 휘도가
1e4를 넘으므로, 손실에서는 extrapolate=True로 1e4 초과 구간의 gradient를 유지합니다.
메트릭은 공식 클램프를 그대로 씁니다.
"""

import torch
import torch.nn as nn


class PU21Encoder(nn.Module):
    """
    PU21 인코딩: V = p7 * (((p1 + p2 * Y^p4) / (1 + p3 * Y^p4))^p5 - p6)

    Args:
        extrapolate: True면 Y > L_MAX에서 V(L_MAX) + k * ln(Y / L_MAX)로 잇는다.
                     k는 L_MAX에서의 기울기이므로 값과 1차 미분이 연속이다.

    Example:
        >>> pu21 = PU21Encoder()
        >>> pu21(torch.tensor([1.0, 100.0, 1000.0]))
        tensor([ 36.54, 256.38, 420.10])
    """

    # banding_glare 계수
    P = (0.353487901, 0.3734658629, 8.277049286e-05, 0.9062562627, 0.09150303166, 0.9099517204, 596.3148142)
    L_MIN = 0.005
    L_MAX = 10000.0

    def __init__(self, extrapolate: bool = False):
        super().__init__()
        self.extrapolate = extrapolate

        p1, p2, p3, p4, p5, _, p7 = self.P
        y = self.L_MAX ** p4
        base = (p1 + p2 * y) / (1 + p3 * y)
        self.slope_at_max = p7 * p5 * base ** (p5 - 1) * (p2 - p1 * p3) / (1 + p3 * y) ** 2 * p4 * y

    def forward(self, luminance: torch.Tensor) -> torch.Tensor:
        """물리적 휘도(cd/m²)를 PU21 값으로 변환한다."""
        p1, p2, p3, p4, p5, p6, p7 = self.P
        y = luminance.clamp(self.L_MIN, self.L_MAX) ** p4
        encoded = (p7 * (((p1 + p2 * y) / (1 + p3 * y)) ** p5 - p6)).clamp(min=0)
        if self.extrapolate:
            encoded = encoded + self.slope_at_max * torch.log(luminance.clamp(min=self.L_MAX) / self.L_MAX)
        return encoded

    def encode(self, luminance: torch.Tensor) -> torch.Tensor:
        """forward의 별칭"""
        return self.forward(luminance)

    def inverse(self, encoded: torch.Tensor) -> torch.Tensor:
        """PU21 값을 휘도로 되돌린다. [L_MIN, L_MAX] 범위의 값만 유효하다."""
        p1, p2, p3, p4, p5, p6, p7 = self.P
        v = (encoded / p7 + p6).clamp(min=0) ** (1.0 / p5)
        return ((v - p1).clamp(min=0) / (p2 - p3 * v)) ** (1.0 / p4)

    def extra_repr(self) -> str:
        return f'extrapolate={self.extrapolate}'


# L_phys를 GAN 손실과 같은 규모로 맞추는 정규화 상수 (PU21(100 cd/m²))
PU21_NORM = 256.38
PU21_PEAK = 595.39
