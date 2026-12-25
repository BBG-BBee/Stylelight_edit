"""
NFoV HDR 입력의 조명 추정 진입점

before_image/ 아래의 HDR 이미지마다 파노라마를 생성합니다. 경로는 PTI_utils/paths_config.py에서 설정합니다.
fisheye 출력과 평가는 inference/validation_pipeline.py와 evaluate_physical.py를 사용하세요.
"""
import glob

# CUDA 환경 설정 (매번 자동 적용)
from setup_env import setup_cuda_environment
setup_cuda_environment(verbose=True)  # False는 환경 설정 메시지 최소화

from PTI_utils import hyperparameters
from training.coaches.my_coach import MyCoach
from utils.hdr_utils import focal_to_vfov


def run():
    if hyperparameters.edit:
        raise NotImplementedError('조명 편집(MyEditor)은 LDR 전용 경로라 HDR 모델에서 동작하지 않습니다.')

    # 대화형 초점거리 입력
    focal_input = input('렌즈 초점거리 입력 (mm, 풀프레임 환산, 기본값 23): ').strip()
    focal_mm = float(focal_input) if focal_input else 23.0
    vfov = focal_to_vfov(focal_mm)
    print(f'[FOV] {focal_mm}mm → vFOV={vfov:.1f}°')

    root_path = './before_image/'
    dataloader = sorted(glob.glob(root_path + '*exr') + glob.glob(root_path + '*hdr'))
    MyCoach(dataloader, vfov=vfov).train()


if __name__ == '__main__':
    run()
