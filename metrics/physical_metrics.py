"""
물리적 정합성 평가 메트릭

DGP(주광 눈부심 확률) 계산을 위한 물리적 휘도 정확도를 평가합니다.

주요 메트릭:
1. ΔEv (수직 조도 오차율): <10% 목표
2. RMSE_trans (전이 구간 RMSE): 300~1000 cd/m² 영역
3. DGP Class Accuracy: 눈부심 등급 분류 정확도

사용법:
    from metrics.physical_metrics import PhysicalMetrics

    metrics = PhysicalMetrics()
    results = metrics.evaluate(pred_hdr, gt_hdr)
    print(f"ΔEv: {results['summary']['delta_ev_rel']:.2f}%")

한계: 입력 영역 밖의 Ev(Laval 중앙값 75%)는 모델 예측이라 절대 휘도가 보장되지 않는다.
또한 정답이 로그 도메인 리사이즈로 만들어진 경우 그 편향은 ΔEv에 드러나지 않는다.
"""

import math

import torch
import numpy as np
from typing import Dict, Optional, List

LUMA_WEIGHTS = {
    'rec709': (0.2126, 0.7152, 0.0722),
    'radiance': (0.265, 0.670, 0.065),  # evalglare와 같은 계수 (휘도 = 179 × Σ, 값이 이미 cd/m²면 곱하지 않음)
}


class PhysicalMetrics:
    """
    물리적 정합성 평가 메트릭 클래스

    DGP 계산에 필요한 휘도 정확도를 다양한 관점에서 평가합니다.

    Args:
        T_onset: 전이 구간 시작 임계값 (cd/m²)
        T_peak: 전이 구간 종료 임계값 (cd/m²)
        dgp_thresholds: DGP 등급 임계값
        luma: 휘도 계수 ('rec709' 또는 'radiance')
    """

    # DGP 등급 경계 (Wienold & Christoffersen 계열)
    DGP_CLASSES = {
        'imperceptible': (0.0, 0.35),      # 감지 불가
        'perceptible': (0.35, 0.40),        # 감지 가능
        'disturbing': (0.40, 0.45),         # 방해됨
        'intolerable': (0.45, 1.0),         # 견딜 수 없음
    }

    def __init__(self,
                 T_onset: float = 300.0,
                 T_peak: float = 1000.0,
                 dgp_thresholds: Optional[Dict] = None,
                 luma: str = 'rec709'):
        self.T_onset = T_onset
        self.T_peak = T_peak
        self.dgp_thresholds = dgp_thresholds or self.DGP_CLASSES
        self.luma = luma

    def rgb_to_luminance(self, rgb: torch.Tensor) -> torch.Tensor:
        """
        RGB를 휘도로 변환 (self.luma 계수)

        Args:
            rgb: RGB 이미지 (B, 3, H, W) 또는 (3, H, W)

        Returns:
            luminance: 휘도 (B, 1, H, W) 또는 (1, H, W)
        """
        if rgb.dim() == 3:
            rgb = rgb.unsqueeze(0)

        weights = torch.tensor(LUMA_WEIGHTS[self.luma], device=rgb.device, dtype=rgb.dtype)
        luminance = (rgb * weights.view(1, 3, 1, 1)).sum(dim=1, keepdim=True)

        return luminance

    @staticmethod
    def ev_weights(H: int, W: int, projection: str = 'equirect', yaw: float = 0.0,
                   device=None, dtype=torch.float64) -> torch.Tensor:
        """
        픽셀별 Ev 가중치 cos(입사각) × dΩ. 균일 휘도 L이면 합 × L = πL 이다.

        Args:
            projection: 'equirect' (H, 2H, 가운데 열이 방위 0) 또는 'fisheye' (N, N, 등거리 180°)
            yaw: equirect의 시선 방위 (라디안, +오른쪽)
        """
        if projection == 'equirect':
            lat = math.pi / 2 - (torch.arange(H, device=device, dtype=dtype) + 0.5) / H * math.pi
            lon = (torch.arange(W, device=device, dtype=dtype) + 0.5) / W * 2 * math.pi - math.pi
            lat_grid, lon_grid = torch.meshgrid(lat, lon, indexing='ij')
            solid_angle = torch.cos(lat_grid) * (math.pi / H) * (2 * math.pi / W)
            cos_incidence = (torch.cos(lat_grid) * torch.cos(lon_grid - yaw)).clamp(min=0)
            return solid_angle * cos_incidence
        if projection == 'fisheye':
            assert H == W, 'fisheye 입력은 정사각형이어야 합니다'
            c = (torch.arange(H, device=device, dtype=dtype) + 0.5) / H * 2 - 1
            y, x = torch.meshgrid(c, c, indexing='ij')
            r = torch.sqrt(x ** 2 + y ** 2)
            theta = r * (math.pi / 2)
            solid_angle = (math.pi / 2) * torch.sin(theta) / r * (2 / H) ** 2
            return torch.where(r <= 1.0, solid_angle * torch.cos(theta), torch.zeros_like(r))
        raise ValueError(f'지원하지 않는 투영입니다: {projection}')

    def _valid_luminance(self, hdr: torch.Tensor, valid: Optional[torch.Tensor]) -> torch.Tensor:
        lum = self.rgb_to_luminance(hdr)
        return lum[valid.bool()] if valid is not None else lum.flatten()

    def compute_vertical_illuminance(self, hdr_image: torch.Tensor, projection: str = 'equirect',
                                     valid: Optional[torch.Tensor] = None, yaw: float = 0.0) -> torch.Tensor:
        """
        수직 조도 (Ev) 계산: Ev = ∫ L cos(θ) dΩ

        Args:
            hdr_image: HDR 이미지 (B, 3, H, W)
            projection: 'equirect' 또는 'fisheye'
            valid: (B, 1, H, W) 유효 마스크. False인 픽셀은 적분에서 제외한다.
            yaw: equirect의 시선 방위 (라디안)

        Returns:
            Ev: 수직 조도 (B,) [lux]
        """
        B, C, H, W = hdr_image.shape
        if projection == 'equirect':
            assert W == 2 * H, 'equirect 입력은 2:1 비율이어야 합니다'
        luminance = self.rgb_to_luminance(hdr_image).to(torch.float64)
        weight = self.ev_weights(H, W, projection, yaw, device=hdr_image.device).view(1, 1, H, W)
        if valid is not None:
            weight = weight * valid.to(torch.float64)
        return (luminance * weight).sum(dim=[1, 2, 3])

    def delta_ev(self,
                 pred_hdr: torch.Tensor,
                 gt_hdr: torch.Tensor,
                 projection: str = 'equirect',
                 valid: Optional[torch.Tensor] = None,
                 yaw: float = 0.0) -> Dict[str, float]:
        """
        수직 조도 오차율 (ΔEv) 계산

        목표: <10%

        Args:
            pred_hdr: 예측 HDR 이미지
            gt_hdr: 정답 HDR 이미지
            projection, valid, yaw: compute_vertical_illuminance와 같다

        Returns:
            metrics: {
                'pred_ev': 예측 Ev [lux],
                'gt_ev': 정답 Ev [lux],
                'delta_ev_abs': 절대 오차 [lux],
                'delta_ev_rel': 상대 오차율 [%] (정답 Ev가 0이면 NaN),
                'delta_ev_signed': 부호 있는 상대 오차율 [%]
            }
        """
        pred_ev = self.compute_vertical_illuminance(pred_hdr, projection, valid, yaw)
        gt_ev = self.compute_vertical_illuminance(gt_hdr, projection, valid, yaw)

        delta = pred_ev - gt_ev
        safe_gt = torch.where(gt_ev > 0, gt_ev, torch.full_like(gt_ev, float('nan')))

        return {
            'pred_ev': pred_ev.mean().item(),
            'gt_ev': gt_ev.mean().item(),
            'delta_ev_abs': delta.abs().mean().item(),
            'delta_ev_rel': (delta.abs() / safe_gt * 100).mean().item(),
            'delta_ev_signed': (delta / safe_gt * 100).mean().item()
        }

    def rmse_transition_zone(self,
                             pred_hdr: torch.Tensor,
                             gt_hdr: torch.Tensor,
                             valid: Optional[torch.Tensor] = None) -> Dict[str, float]:
        """
        전이 구간 (T_onset ~ T_peak) RMSE 계산

        DGP 계산에 가장 중요한 휘도 영역의 오차를 측정합니다.

        Args:
            pred_hdr: 예측 HDR 이미지
            gt_hdr: 정답 HDR 이미지
            valid: (B, 1, H, W) 유효 마스크

        Returns:
            metrics: {
                'rmse_transition': 전이 구간 RMSE [cd/m²] (정답 휘도 기준 마스크),
                'rmse_transition_pred': 전이 구간 RMSE (예측 휘도 기준 마스크),
                'rmse_background': 배경 구간 RMSE,
                'rmse_glare': 눈부심 구간 RMSE,
                'rmse_total': 전체 RMSE
            }
            해당 구간에 픽셀이 없으면 NaN이며, pixel_count로 구분한다.
        """
        pred_lum = self.rgb_to_luminance(pred_hdr)
        gt_lum = self.rgb_to_luminance(gt_hdr)

        if valid is None:
            valid = torch.ones_like(gt_lum, dtype=torch.bool)
        valid = valid.bool()

        # 구간 마스크
        bg_mask = (gt_lum < self.T_onset) & valid
        trans_mask = (gt_lum >= self.T_onset) & (gt_lum < self.T_peak) & valid
        glare_mask = (gt_lum >= self.T_peak) & valid
        trans_mask_pred = (pred_lum >= self.T_onset) & (pred_lum < self.T_peak) & valid

        # 오차 계산
        diff = pred_lum - gt_lum
        sq_diff = diff ** 2

        # 구간별 RMSE
        def safe_rmse(sq_diff, mask):
            if mask.sum() > 0:
                return torch.sqrt(sq_diff[mask].mean()).item()
            return float('nan')

        return {
            'rmse_transition': safe_rmse(sq_diff, trans_mask),
            'rmse_transition_pred': safe_rmse(sq_diff, trans_mask_pred),
            'rmse_background': safe_rmse(sq_diff, bg_mask),
            'rmse_glare': safe_rmse(sq_diff, glare_mask),
            'rmse_total': safe_rmse(sq_diff, valid),
            'pixel_count_transition': trans_mask.sum().item(),
            'pixel_count_glare': glare_mask.sum().item()
        }

    def classify_dgp(self, dgp_value: float) -> str:
        """
        DGP 값을 등급으로 분류

        Args:
            dgp_value: DGP 값 (0 ~ 1)

        Returns:
            class_name: 등급 이름. NaN이나 음수는 'invalid'
        """
        if not dgp_value >= 0:
            return 'invalid'
        for class_name, (low, high) in self.dgp_thresholds.items():
            if low <= dgp_value < high:
                return class_name
        return 'intolerable'

    def dgp_class_accuracy(self,
                           pred_dgp_list: List[float],
                           gt_dgp_list: List[float]) -> Dict[str, float]:
        """
        DGP 등급 분류 정확도

        Args:
            pred_dgp_list: 예측 DGP 값 리스트
            gt_dgp_list: 정답 DGP 값 리스트

        Returns:
            metrics: {
                'accuracy': 전체 정확도 [%] (유효한 쌍이 없으면 NaN),
                'class_accuracy': 클래스별 정확도 (해당 정답이 없으면 NaN),
                'confusion_matrix': 혼동 행렬,
                'num_valid': 유효한 쌍의 수,
                'num_invalid': 제외된 쌍의 수
            }
        """
        pairs = [(self.classify_dgp(p), self.classify_dgp(g)) for p, g in zip(pred_dgp_list, gt_dgp_list)]
        valid_pairs = [(p, g) for p, g in pairs if p != 'invalid' and g != 'invalid']
        pred_classes = [p for p, _ in valid_pairs]
        gt_classes = [g for _, g in valid_pairs]

        # 전체 정확도
        correct = sum(p == g for p, g in zip(pred_classes, gt_classes))
        accuracy = (correct / len(pred_classes)) * 100 if pred_classes else float('nan')

        # 클래스별 정확도
        class_names = list(self.dgp_thresholds.keys())
        class_accuracy = {}
        for cls in class_names:
            cls_indices = [i for i, g in enumerate(gt_classes) if g == cls]
            if cls_indices:
                cls_correct = sum(pred_classes[i] == cls for i in cls_indices)
                class_accuracy[cls] = (cls_correct / len(cls_indices)) * 100
            else:
                class_accuracy[cls] = float('nan')

        # 혼동 행렬
        confusion = {gt: {pred: 0 for pred in class_names} for gt in class_names}
        for p, g in zip(pred_classes, gt_classes):
            confusion[g][p] += 1

        return {
            'accuracy': accuracy,
            'class_accuracy': class_accuracy,
            'confusion_matrix': confusion,
            'num_valid': len(valid_pairs),
            'num_invalid': len(pairs) - len(valid_pairs)
        }

    def luminance_histogram_similarity(self,
                                       pred_hdr: torch.Tensor,
                                       gt_hdr: torch.Tensor,
                                       n_bins: int = 100,
                                       valid: Optional[torch.Tensor] = None) -> Dict[str, float]:
        """
        휘도 히스토그램 유사도

        로그 스케일 휘도 분포의 유사성을 측정합니다.

        Args:
            pred_hdr: 예측 HDR
            gt_hdr: 정답 HDR
            n_bins: 히스토그램 빈 수
            valid: (B, 1, H, W) 유효 마스크

        Returns:
            metrics: {
                'histogram_intersection': 히스토그램 교차 (높을수록 좋음),
                'kl_divergence': KL 발산 (낮을수록 좋음),
                'earth_mover_distance': EMD (낮을수록 좋음)
            }
        """
        pred_lum = self._valid_luminance(pred_hdr, valid)
        gt_lum = self._valid_luminance(gt_hdr, valid)

        # 로그 스케일 변환
        pred_log = torch.log10(pred_lum + 1e-6)
        gt_log = torch.log10(gt_lum + 1e-6)

        # 공통 범위 결정
        min_val = min(pred_log.min().item(), gt_log.min().item())
        max_val = max(pred_log.max().item(), gt_log.max().item())

        # 히스토그램 계산
        pred_hist = torch.histc(pred_log, bins=n_bins, min=min_val, max=max_val)
        gt_hist = torch.histc(gt_log, bins=n_bins, min=min_val, max=max_val)

        # 정규화
        pred_hist = pred_hist / (pred_hist.sum() + 1e-6)
        gt_hist = gt_hist / (gt_hist.sum() + 1e-6)

        # 히스토그램 교차
        intersection = torch.min(pred_hist, gt_hist).sum().item()

        # KL 발산 (pred || gt)
        kl_div = (pred_hist * torch.log((pred_hist + 1e-10) / (gt_hist + 1e-10))).sum().item()

        # EMD (1D Wasserstein distance)
        pred_cdf = torch.cumsum(pred_hist, dim=0)
        gt_cdf = torch.cumsum(gt_hist, dim=0)
        emd = torch.abs(pred_cdf - gt_cdf).sum().item() / n_bins

        return {
            'histogram_intersection': intersection,
            'kl_divergence': kl_div,
            'earth_mover_distance': emd
        }

    def peak_luminance_accuracy(self,
                                pred_hdr: torch.Tensor,
                                gt_hdr: torch.Tensor,
                                top_k: int = 100,
                                valid: Optional[torch.Tensor] = None) -> Dict[str, float]:
        """
        피크 휘도 정확도

        눈부심 소스(광원) 영역의 휘도 정확도를 측정합니다.

        Args:
            pred_hdr: 예측 HDR
            gt_hdr: 정답 HDR
            top_k: 상위 K개 픽셀 고려
            valid: (B, 1, H, W) 유효 마스크

        Returns:
            metrics: {
                'peak_pred': 예측 최대 휘도,
                'peak_gt': 정답 최대 휘도,
                'peak_error_rel': 피크 상대 오차 [%],
                'top_k_rmse': 상위 K개 픽셀 RMSE
            }
        """
        pred_lum = self._valid_luminance(pred_hdr, valid)
        gt_lum = self._valid_luminance(gt_hdr, valid)

        # 최대값
        peak_pred = pred_lum.max().item()
        peak_gt = gt_lum.max().item()
        peak_error = abs(peak_pred - peak_gt) / (peak_gt + 1e-6) * 100

        # 상위 K개 픽셀
        _, gt_top_indices = torch.topk(gt_lum, min(top_k, len(gt_lum)))
        pred_top_values = pred_lum[gt_top_indices]
        gt_top_values = gt_lum[gt_top_indices]

        top_k_rmse = torch.sqrt(((pred_top_values - gt_top_values) ** 2).mean()).item()

        return {
            'peak_pred': peak_pred,
            'peak_gt': peak_gt,
            'peak_error_rel': peak_error,
            'top_k_rmse': top_k_rmse
        }

    def pu21_psnr(self, pred_hdr: torch.Tensor, gt_hdr: torch.Tensor,
                  valid: Optional[torch.Tensor] = None) -> Dict[str, float]:
        """
        PU21 인코딩 후 PSNR 계산

        공식 PU21(banding_glare)과 고정 peak PU21(1e4)=595.39를 쓴다.

        Args:
            pred_hdr: 예측 HDR 이미지 (B, 3, H, W)
            gt_hdr: 정답 HDR 이미지 (B, 3, H, W)
            valid: (B, 1, H, W) 유효 마스크

        Returns:
            pu21_psnr: PU21-PSNR 값 (dB)
            pu21_mse: PU21 도메인 MSE
        """
        from training.pu21 import PU21Encoder, PU21_PEAK

        encoder = PU21Encoder()
        pred_pu = encoder(self._valid_luminance(pred_hdr, valid))
        gt_pu = encoder(self._valid_luminance(gt_hdr, valid))

        mse = ((pred_pu - gt_pu) ** 2).mean().item()
        psnr = 10 * np.log10(PU21_PEAK ** 2 / mse) if mse > 0 else float('inf')

        return {
            'pu21_psnr': psnr,
            'pu21_mse': mse
        }

    def evaluate(self,
                 pred_hdr: torch.Tensor,
                 gt_hdr: torch.Tensor,
                 projection: str = 'equirect',
                 valid: Optional[torch.Tensor] = None) -> Dict[str, any]:
        """
        종합 평가

        모든 물리적 메트릭을 계산합니다.

        Args:
            pred_hdr: 예측 HDR 이미지 (B, 3, H, W)
            gt_hdr: 정답 HDR 이미지 (B, 3, H, W)
            projection: 'equirect' 또는 'fisheye'
            valid: (B, 1, H, W) 유효 마스크

        Returns:
            metrics: 모든 메트릭 딕셔너리
        """
        results = {}

        # 수직 조도 오차
        ev_metrics = self.delta_ev(pred_hdr, gt_hdr, projection, valid)
        results.update({f'ev_{k}': v for k, v in ev_metrics.items()})

        # 전이 구간 RMSE
        rmse_metrics = self.rmse_transition_zone(pred_hdr, gt_hdr, valid)
        results.update({f'rmse_{k}': v for k, v in rmse_metrics.items()})

        # 히스토그램 유사도
        hist_metrics = self.luminance_histogram_similarity(pred_hdr, gt_hdr, valid=valid)
        results.update({f'hist_{k}': v for k, v in hist_metrics.items()})

        # 피크 휘도 정확도
        peak_metrics = self.peak_luminance_accuracy(pred_hdr, gt_hdr, valid=valid)
        results.update({f'peak_{k}': v for k, v in peak_metrics.items()})

        # PU21-PSNR
        pu21_metrics = self.pu21_psnr(pred_hdr, gt_hdr, valid)
        results.update({f'pu21_{k}': v for k, v in pu21_metrics.items()})

        # 요약
        results['summary'] = {
            'delta_ev_rel': ev_metrics['delta_ev_rel'],
            'rmse_transition': rmse_metrics['rmse_transition'],
            'histogram_intersection': hist_metrics['histogram_intersection'],
            'peak_error_rel': peak_metrics['peak_error_rel'],
            'pu21_psnr': pu21_metrics['pu21_psnr']
        }

        return results

    def print_report(self, metrics: Dict[str, any]):
        """평가 결과 출력"""
        print('\n' + '=' * 60)
        print('물리적 정합성 평가 결과')
        print('=' * 60)

        print('\n[수직 조도 (Ev)]')
        print(f"  예측 Ev: {metrics.get('ev_pred_ev', 0):.2f} lux")
        print(f"  정답 Ev: {metrics.get('ev_gt_ev', 0):.2f} lux")
        print(f"  ΔEv (상대): {metrics.get('ev_delta_ev_rel', 0):.2f}% {'✓' if metrics.get('ev_delta_ev_rel', 100) < 10 else '✗'}")

        print('\n[RMSE by Zone]')
        print(f"  배경 (< {self.T_onset} cd/m²): {metrics.get('rmse_rmse_background', 0):.2f} cd/m²")
        print(f"  전이 ({self.T_onset}-{self.T_peak} cd/m²): {metrics.get('rmse_rmse_transition', 0):.2f} cd/m²")
        print(f"  눈부심 (≥ {self.T_peak} cd/m²): {metrics.get('rmse_rmse_glare', 0):.2f} cd/m²")
        print(f"  전체: {metrics.get('rmse_rmse_total', 0):.2f} cd/m²")

        print('\n[휘도 분포]')
        print(f"  히스토그램 교차: {metrics.get('hist_histogram_intersection', 0):.4f}")
        print(f"  KL 발산: {metrics.get('hist_kl_divergence', 0):.4f}")
        print(f"  EMD: {metrics.get('hist_earth_mover_distance', 0):.4f}")

        print('\n[피크 휘도]')
        print(f"  예측 최대: {metrics.get('peak_peak_pred', 0):.2f} cd/m²")
        print(f"  정답 최대: {metrics.get('peak_peak_gt', 0):.2f} cd/m²")
        print(f"  피크 오차: {metrics.get('peak_peak_error_rel', 0):.2f}%")

        print('\n[PU21-PSNR]')
        print(f"  PU21-PSNR: {metrics.get('pu21_pu21_psnr', 0):.2f} dB")
        print(f"  PU21-MSE: {metrics.get('pu21_pu21_mse', 0):.6f}")

        print('\n' + '=' * 60)
