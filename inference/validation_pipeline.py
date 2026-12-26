"""
검증 파이프라인 (Validation Pipeline)

NFoV HDR 입력 → HDR 파노라마 생성 → 원형어안 HDR 출력

워크플로우:
1. NFoV HDR 이미지를 512×1024 ERP에 배치 (초점거리에 따라 vFOV 계산)
2. GAN Inversion으로 w와 노출 배율 s를 구하고 G(w)·s로 파노라마 생성
3. 입력 영역은 실측값으로 덮어씀 (--no-composite로 끔)
4. 전방 180° 영역 크롭 (512x512)
5. 초해상도 (512x512 → 1024x1024)
6. Angular Fisheye 변환 (-vta)
7. Radiance HDR 파일 저장 (evalglare 호환, 179 계수 반영)

절대 휘도: 덮어쓰기를 켜면 입력 영역은 입력 HDR의 실측값을 따르고, 입력 밖은 모델 예측입니다.
입력 HDR이 cd/m²로 보정돼 있지 않으면 출력 전체가 그만큼 틀어집니다.

evalglare 실행은 사용자가 직접 수행합니다.

사용법:
    python inference/validation_pipeline.py --checkpoint stage2.pkl --input nfov.exr --focal_mm 23 --output fisheye.hdr
"""

import argparse
import copy
import math
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

# 프로젝트 루트 추가
sys.path.insert(0, str(Path(__file__).parent.parent))

import dnnlib
import legacy
from inference.super_resolution import HDRUpscaler, verify_luminance_preservation
from skylibs import ezexr
from torch_utils.misc import set_tf32
from training.projectors import w_projector
from training.s2r_adapter import get_s2r_adapter_parameters
from utils.hdr_utils import focal_to_vfov, nfov_to_erp, photo_border, read_hdr_cdm2, write_radiance_hdr

FISHEYE_VIEW = '-vta -vv 180 -vh 180'
TUNE_STEPS = dict(none=0, adapter=100, all=100, pti=350)  # 튜닝 방식별 기본 스텝


class ValidationPipeline:
    """
    HDR 파노라마 검증 파이프라인

    Args:
        generator: 학습된 Generator 모델
        upscaler: HDRUpscaler (None이면 업스케일하지 않음)
        device: 디바이스
    """

    def __init__(self, generator: torch.nn.Module, upscaler: Optional[torch.nn.Module] = None, device: str = 'cuda'):
        set_tf32()
        self.device = torch.device(device)
        self.G = generator.to(self.device).eval().requires_grad_(False)
        self.upscaler = upscaler
        self._w_stats = None

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str, sr: str = 'swinir', sr_model_path: Optional[str] = None, device: str = 'cuda') -> 'ValidationPipeline':
        """
        체크포인트에서 파이프라인 생성

        Args:
            checkpoint_path: Stage 1 또는 Stage 2 스냅샷
            sr: 'swinir', 'bicubic', 'none'
            sr_model_path: SwinIR 가중치 경로 (sr='swinir'일 때 필수)
            device: 디바이스
        """
        print(f'체크포인트 로드 중: {checkpoint_path}')
        with dnnlib.util.open_url(checkpoint_path) as f:
            generator = legacy.load_network_pkl(f)['G_ema']
        return cls(generator, HDRUpscaler(mode=sr, model_path=sr_model_path, device=device), device)

    def generate_panorama(self, z: Optional[torch.Tensor] = None, truncation_psi: float = 0.7) -> torch.Tensor:
        """
        랜덤 또는 지정된 latent로 파노라마를 생성합니다. 입력이 없으므로 앵커 기준 상대값입니다.

        Returns:
            panorama: Equirectangular HDR (B, 3, H, 2H)
        """
        if z is None:
            z = torch.randn(1, self.G.z_dim, device=self.device)
        with torch.no_grad():
            w = self.G.mapping(z, None, truncation_psi=truncation_psi)
            return self.G.synthesis(w, noise_mode='const')

    def estimate_from_nfov(self, image: np.ndarray, vfov: float, azimuth: float = 0.0, elevation: float = 0.0, roll: float = 0.0,
                           inv_steps: int = 450, tune: str = 'none', tune_steps: Optional[int] = None, tta: bool = False,
                           composite_input: bool = True, lambda_struct: float = 1.0, w_radius: float = 1.0) -> Dict:
        """
        NFoV HDR에서 절대 휘도 파노라마를 추정합니다.

        Args:
            image: (H, W, 3) NFoV HDR (cd/m²)
            vfov: 수직 화각 (도)
            azimuth, elevation, roll: 카메라 방향 (라디안)
            inv_steps: inversion 스텝 수
            tune: 'none', 'adapter', 'all', 'pti'. 어댑터가 없는 Generator에서 'adapter'는 'none'이 됩니다.
                'pti'는 StyleLight의 원래 방식입니다. G 전체를 입력 영역에만 맞추고 입력 밖은 묶지 않습니다.
            tune_steps: 튜닝 스텝 수. None이면 방식별 기본값 (TUNE_STEPS). 'pti'는 LPIPS 기준에 닿으면 먼저 멈춥니다.
            tta: True면 Test-Time Adaptation 사용 (새 도메인 전용)
            composite_input: True면 입력 영역을 실측값으로 덮어씁니다. 이때는 선형 면적 평균으로 줄인 값을 씁니다.
            lambda_struct: 구조 손실(VGG) 가중치. 0이면 VGG를 쓰지 않습니다.
            w_radius: w와 W 평균의 거리 상한 (w_std 단위)

        Returns:
            dict(panorama, panorama_model, masked_pano, mask, w, log_s[, uncertainty, scale1, scale2])
            panorama_model은 덮어쓰기 전의 모델 출력입니다.
        """
        placement = dict(azimuth=azimuth, elevation=elevation, roll=roll, erp_h=self.G.img_resolution)
        pano, mask = nfov_to_erp(image, vfov, **placement)
        if not mask.any():
            raise ValueError('사진에 값이 있는 픽셀이 없습니다')
        target = torch.from_numpy(pano.transpose(2, 0, 1)[None].copy()).to(self.device)
        mask = torch.from_numpy(mask[None, None].astype(np.float32)).to(self.device)
        if self._w_stats is None:
            self._w_stats = w_projector.compute_w_stats(self.G, self.device)

        results = dict(masked_pano=target, mask=mask)
        if tta:
            from inference.tta import run_tta
            tta_result = run_tta(self.G, target, mask, inv_steps=inv_steps, tune_steps=tune_steps if tune_steps is not None else TUNE_STEPS['adapter'], lambda_struct=lambda_struct, w_radius=w_radius, w_stats=self._w_stats, device=self.device)
            panorama, w, log_s = tta_result['panorama'], tta_result['w'], tta_result['log_s']
            results.update(uncertainty=tta_result['uncertainty'], scale1=tta_result['scale1'], scale2=tta_result['scale2'])
        else:
            inversion = w_projector.project(self.G, target, mask, num_steps=inv_steps, w_stats=self._w_stats, lambda_struct=lambda_struct, struct_crop=True, w_radius=w_radius, device=self.device)
            w, log_s = inversion.w, inversion.log_s
            generator = self.G
            if tune == 'adapter' and not get_s2r_adapter_parameters(generator):
                tune = 'none'
            tune_steps = tune_steps if tune_steps is not None else TUNE_STEPS[tune]
            if tune == 'pti':
                generator, results['pti_steps'] = w_projector.pivotal_tuning(copy.deepcopy(self.G), w, log_s, target, mask, num_steps=tune_steps, device=self.device)
            elif tune != 'none':
                generator = w_projector.tune_generator(copy.deepcopy(self.G), w, log_s, target, mask, mode=tune, num_steps=tune_steps, lambda_struct=lambda_struct, device=self.device)
            with torch.no_grad():
                panorama = generator.synthesis(w.repeat([1, self.G.num_ws, 1]), noise_mode='const') * torch.exp(log_s).view(-1, 1, 1, 1)

        results.update(panorama=panorama, panorama_model=panorama, w=w, log_s=log_s)
        if composite_input:
            measured, _mask = nfov_to_erp(image, vfov, linear=True, **placement)
            measured = torch.from_numpy(measured.transpose(2, 0, 1)[None].copy()).to(self.device)
            results['panorama'] = mask * measured + (1 - mask) * panorama
        return results

    def crop_forward_hemisphere(self, equirect: torch.Tensor, azimuth: float = 0.0) -> torch.Tensor:
        """
        Equirectangular에서 시선 방위 기준 전방 180° 영역 추출

        Args:
            equirect: Equirectangular 이미지 (B, 3, H, 2H)
            azimuth: 시선 방위 (라디안, +오른쪽)

        Returns:
            cropped: 전방 반구 이미지 (B, 3, H, H)
        """
        _B, _C, H, W = equirect.shape
        shift = -int(round(azimuth / (2 * math.pi) * W))
        rolled = torch.roll(equirect, shifts=shift, dims=3) if shift != 0 else equirect
        start = W // 4
        return rolled[..., start:start + H]

    def upscale(self, image: torch.Tensor) -> torch.Tensor:
        """초해상도. upscaler가 없으면 그대로 반환합니다."""
        return image if self.upscaler is None else self.upscaler(image)

    def equirect_to_angular_fisheye(self, equirect: torch.Tensor, fov: float = 180.0) -> torch.Tensor:
        """
        전방 반구 크롭을 Angular Fisheye (-vta)로 변환합니다.

        등거리 투영: 화면 반경 r에 대해 정면과의 각도 θ = r × fov/2

        Args:
            equirect: 전방 반구 크롭 (B, 3, H, H). 가로는 방위 ±90°, 세로는 고도 ±90°
            fov: 시야각 (기본값: 180°)

        Returns:
            fisheye: Angular Fisheye 이미지 (B, 3, H, H), 원 밖은 0
        """
        B, _C, H, W = equirect.shape
        assert H == W, 'Input must be square for fisheye conversion'
        device, dtype = equirect.device, equirect.dtype

        half_fov = math.radians(fov) / 2
        c = (torch.arange(H, device=device, dtype=dtype) + 0.5) / H * 2 - 1
        y, x = torch.meshgrid(c, c, indexing='ij')   # x: 오른쪽, y: 아래
        r = torch.sqrt(x ** 2 + y ** 2)
        theta = r * half_fov
        s = torch.where(r > 1e-8, torch.sin(theta) / r, torch.full_like(r, half_fov))
        dx, dy, dz = x * s, y * s, torch.cos(theta)  # 오른쪽, 아래, 정면
        az, el = torch.atan2(dx, dz), torch.asin(dy.clamp(-1, 1))
        grid = torch.stack([az / (math.pi / 2), el / (math.pi / 2)], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)
        out = F.grid_sample(equirect, grid, mode='bilinear', padding_mode='border', align_corners=False)
        return out * (r <= 1.0).to(dtype)

    def to_fisheye(self, panorama: torch.Tensor, azimuth: float = 0.0) -> Dict:
        """파노라마를 크롭, 초해상도, fisheye 변환합니다."""
        cropped = self.crop_forward_hemisphere(panorama, azimuth)
        upscaled = self.upscale(cropped)
        return dict(cropped=cropped, upscaled=upscaled, fisheye=self.equirect_to_angular_fisheye(upscaled))

    def save_radiance_hdr(self, image: torch.Tensor, output_path: str) -> str:
        """fisheye 결과를 evalglare용 Radiance HDR로 저장합니다 (cd/m² → W/sr/m², VIEW 헤더 포함)."""
        if image.dim() == 4:
            image = image[0]
        write_radiance_hdr(output_path, image.detach().cpu().numpy().transpose(1, 2, 0), view=FISHEYE_VIEW)
        print(f'HDR 저장 완료: {output_path}')
        return output_path

    def run(self,
            z: Optional[torch.Tensor] = None,
            input_path: Optional[str] = None,
            vfov: Optional[float] = None,
            azimuth: float = 0.0,
            elevation: float = 0.0,
            roll: float = 0.0,
            output_path: str = 'output_fisheye.hdr',
            truncation_psi: float = 0.7,
            inv_steps: int = 450,
            tune: str = 'none',
            tune_steps: Optional[int] = None,
            tta: bool = False,
            composite_input: bool = True,
            save_intermediate: bool = False,
            lambda_struct: float = 1.0,
            w_radius: float = 1.0,
            focal_mm: float = 23.0) -> Dict:
        """
        전체 파이프라인 실행

        Args:
            z: latent 벡터 (input_path가 없을 때만 사용)
            input_path: NFoV HDR 입력 경로. 없으면 랜덤 생성 (상대값)
            vfov: 수직 화각 (도). None이면 focal_mm과 입력 비율로 계산
            azimuth, elevation, roll: 카메라 방향 (라디안)
            output_path: 출력 파일 경로
            truncation_psi: 랜덤 생성의 truncation
            inv_steps, tune, tune_steps, tta, composite_input, lambda_struct, w_radius: estimate_from_nfov 참고
            save_intermediate: 중간 결과를 EXR로 저장
            focal_mm: 렌즈 초점거리 (mm, 풀프레임 환산). vfov를 주면 쓰지 않음

        Returns:
            results: fisheye, panorama, cropped, upscaled, output_path, sr_check 등
        """
        if input_path is not None:
            print('Step 1: NFoV HDR 입력에서 파노라마 추정 중...')
            image = read_hdr_cdm2(input_path)
            if vfov is None:
                vfov = image_vfov(image, focal_mm)
            border = photo_border(image).mean()
            if border > 0:
                print(f'[입력] 사진 가장자리의 값이 0인 영역({border:.2%})은 찍히지 않은 곳으로 보고 모델 출력으로 채웁니다')
            results = self.estimate_from_nfov(image, vfov, azimuth, elevation, roll, inv_steps=inv_steps, tune=tune, tune_steps=tune_steps, tta=tta, composite_input=composite_input, lambda_struct=lambda_struct, w_radius=w_radius)
        else:
            print('Step 1: 파노라마 생성 중 (입력 없음, 상대값)...')
            results = dict(panorama=self.generate_panorama(z, truncation_psi))

        print('Step 2: 크롭, 초해상도, Angular Fisheye 변환 중...')
        results.update(self.to_fisheye(results['panorama'], azimuth))
        results['sr_check'] = verify_luminance_preservation(results['cropped'], results['upscaled'])
        if not results['sr_check']['preserved']:
            print(f"Warning: 초해상도에서 휘도가 보존되지 않았습니다: {results['sr_check']}")

        print('Step 3: HDR 파일 저장 중...')
        results['output_path'] = self.save_radiance_hdr(results['fisheye'], output_path)

        if save_intermediate:
            base = Path(output_path)
            for key in ('panorama', 'cropped', 'upscaled'):
                image = results[key][0].permute(1, 2, 0).cpu().numpy().astype(np.float32)
                ezexr.imwrite(str(base.with_name(f'{base.stem}_{key}.exr')), image, pixeltype='FLOAT')

        print('\n파이프라인 완료!')
        print(f"출력 파일: {results['output_path']}")
        print('\n다음 단계:')
        print(f"  evalglare {FISHEYE_VIEW} {results['output_path']}")
        return results


def image_vfov(image: np.ndarray, focal_mm: float) -> float:
    """입력 사진의 비율과 풀프레임 환산 초점거리로 수직 화각(도)을 구하고 출력합니다."""
    height, width = image.shape[:2]
    vfov = focal_to_vfov(focal_mm, width / height)
    print(f'[FOV] {focal_mm}mm, {width}×{height} → 수직 화각 {vfov:.1f}° (찍은 뒤 잘라낸 사진이면 맞지 않으니 수직 화각을 직접 지정하세요)')
    return vfov


def main():
    parser = argparse.ArgumentParser(description='NFoV HDR → 원형어안 HDR 변환 파이프라인')

    parser.add_argument('--checkpoint', type=str, required=True, help='Stage 2 스냅샷 경로')
    parser.add_argument('--output', type=str, default='output_fisheye.hdr', help='출력 HDR 파일 경로')
    parser.add_argument('--sr', type=str, default='swinir', choices=['swinir', 'bicubic', 'none'], help='초해상도 방식 (기본값: swinir)')
    parser.add_argument('--sr_model', type=str, default=None, help='SwinIR 가중치 경로 (--sr swinir일 때 필수)')
    parser.add_argument('--truncation', type=float, default=0.7, help='랜덤 생성의 truncation psi (기본값: 0.7)')
    parser.add_argument('--seed', type=int, default=None, help='랜덤 시드')
    parser.add_argument('--save_intermediate', action='store_true', help='중간 결과를 EXR로 저장')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='디바이스')

    # NFoV 입력
    parser.add_argument('--input', type=str, default=None, help='NFoV HDR 입력 이미지 경로 (.exr, .hdr)')
    parser.add_argument('--focal_mm', type=float, default=None, help='렌즈 초점거리 (mm, 풀프레임 환산). 수직 화각은 사진 비율에 맞춰 계산. 미지정 시 대화형 입력')
    parser.add_argument('--vfov', type=float, default=None, help='수직 화각 (도). 직접 지정 시 --focal_mm보다 우선')
    parser.add_argument('--az', type=float, default=0.0, help='카메라 방위각 (도, +오른쪽)')
    parser.add_argument('--el', type=float, default=0.0, help='카메라 고도각 (도, +위)')
    parser.add_argument('--roll', type=float, default=0.0, help='카메라 롤 (도, +시계 방향)')
    parser.add_argument('--inv_steps', type=int, default=450, help='Inversion 스텝 수 (기본값: 450)')
    parser.add_argument('--w_radius', type=float, default=1.0, help='w와 W 평균의 거리 상한, w_std 단위 (기본값: 1.0)')
    parser.add_argument('--tune', type=str, default='none', choices=['none', 'adapter', 'all', 'pti'], help='입력에 맞춘 Generator 튜닝. pti는 StyleLight의 원래 방식 (기본값: none)')
    parser.add_argument('--tune_steps', type=int, default=None, help='튜닝 스텝 수 (기본값: pti 350, 나머지 100)')
    parser.add_argument('--composite', action=argparse.BooleanOptionalAction, default=True, help='입력 영역을 실측값으로 덮어쓰기 (기본값: 켬)')
    parser.add_argument('--tta', action='store_true', help='Test-Time Adaptation 사용 (새 도메인 전용)')

    args = parser.parse_args()

    # vFOV 결정: --vfov 직접 지정 > --focal_mm > 대화형 입력
    focal_mm = args.focal_mm
    if args.input is not None and args.vfov is None and focal_mm is None:
        focal_input = input('렌즈 초점거리 입력 (mm, 풀프레임 환산, 기본값 23): ').strip()
        focal_mm = float(focal_input) if focal_input else 23.0

    # 시드 설정
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        torch.backends.cudnn.deterministic = True

    pipeline = ValidationPipeline.from_checkpoint(args.checkpoint, sr=args.sr, sr_model_path=args.sr_model, device=args.device)
    pipeline.run(
        input_path=args.input,
        vfov=args.vfov,
        focal_mm=focal_mm,
        azimuth=math.radians(args.az),
        elevation=math.radians(args.el),
        roll=math.radians(args.roll),
        output_path=args.output,
        truncation_psi=args.truncation,
        inv_steps=args.inv_steps,
        w_radius=args.w_radius,
        tune=args.tune,
        tune_steps=args.tune_steps,
        tta=args.tta,
        composite_input=args.composite,
        save_intermediate=args.save_intermediate,
    )


if __name__ == '__main__':
    main()
