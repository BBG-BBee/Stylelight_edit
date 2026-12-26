# 프로젝트 소개

## StyleLight: 조명 추정 및 편집을 위한 HDR 파노라마 생성

![StyleLight Teaser](../assets/teaser4_page-0001.jpeg)

### 원본 StyleLight 논문 (ECCV 2022)

> **초록:** 본 논문은 LDR(Low-Dynamic-Range) 카메라로 촬영된 단일 제한된 시야각(FOV) 이미지로부터 HDR(High-Dynamic-Range) 실내 파노라마 조명을 생성하는 새로운 조명 추정 및 편집 프레임워크를 제안합니다.

- **저자**: Guangcong Wang, Yinuo Yang, Chen Change Loy, Ziwei Liu
- **소속**: S-Lab, Nanyang Technological University
- [프로젝트 페이지](https://style-light.github.io/)
- [YouTube](https://www.youtube.com/watch?v=sHeWK1MSPg4)
- [arXiv](https://arxiv.org/abs/2207.14811)

---

## 현재 프로젝트: 물리적 정합성 기반 HDR 파노라마 생성

본 프로젝트는 StyleLight 아키텍처를 기반으로, HDR 사진 한 장(풀프레임 환산 23mm, 가로 4:3)으로 **360° HDR 파노라마를 추정**하고 전방 **180°를 원형어안 HDR**로 출력합니다. 렌즈의 초점거리는 바꿀 수 있습니다. 입력 영역은 측정값을 따르고, 입력 밖은 모델 예측입니다.

### 핵심 목표

| 목표 | 설명 |
|------|------|
| **DGP 정합성** | 주광 눈부심 확률(DGP) 계산에 필요한 휘도(cd/m²) 정합성 향상 |
| **전이 구간 복원** | 300~1,000 cd/m² 구간의 휘도 복원 |
| **수직 조도 정확도** | Ev 오차율 10% 미만 목표. 구조 정보 없이 추정한 기준 오차는 중앙값 32.5~38.2%입니다. 입력 밖 Ev는 보장되지 않습니다 |

### 주요 기술

- **2-Stage 학습**: 합성 pseudo-HDR + 실사 HDR(구조) → Laval(물리 보정)
- **노출 정렬**: 모델 출력에 입력 측정값으로 구한 이미지별 배율을 곱함 (`s × G(w)`)
- **S2R-Adapter**: 2-브랜치 도메인 적응 구조
- **DTAM**: 이중 임계값 적응형 마스킹
- **FP32 저장, TF32 계산**: 고휘도가 잘리지 않는 표현 범위 유지

---

## 시스템 요구사항

### 필수 조건

- Linux (WSL2 포함)
- Python 3.10
- NVIDIA GPU + CUDA 12.8 빌드 PyTorch (`torch==2.7.1+cu128`)

### 하드웨어

- 본 학습: NVIDIA RTX 5090 (32GB) 클라우드
- 동작 확인: RTX 4070 Laptop (8GB). 소형 해상도로 전 경로를 확인했고, 512×1024 학습은 1스텝만 확인했습니다.

---

## 빠른 시작

### 1. 환경 설정

```bash
git clone https://github.com/BBG-BBee/Stylelight_edit.git
cd Stylelight_edit
conda create -n stylelight_cu128 python=3.10
conda activate stylelight_cu128
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

자세한 환경 설정은 [환경 설정 가이드](installation.md)를 참조하세요.

### 2. 학습 실행

- Stage 1 데이터 준비: [Stage 1 데이터](../training/data-stage1.md)
- Stage 1/2 학습 방법: [학습 가이드](../training/guide.md)
- 기술적 배경: [통합 보고서](../technical/integrated-report.md)

---

## 인용

연구에 도움이 되었다면 원본 StyleLight 논문을 인용해 주세요:

```bibtex
@inproceedings{wang2022stylelight,
   author    = {Wang, Guangcong and Yang, Yinuo and Loy, Chen Change and Liu, Ziwei},
   title     = {StyleLight: HDR Panorama Generation for Lighting Estimation and Editing},
   booktitle = {European Conference on Computer Vision (ECCV)},
   year      = {2022},
}
```

---

## 관련 링크

- [Text2Light: Zero-Shot Text-Driven HDR Panorama Generation](https://frozenburning.github.io/projects/text2light/)
- [SceneDreamer: Unbounded 3D Scene Generation](https://scene-dreamer.github.io/)
- [Gardner et al. Learning to Predict Indoor Illumination](http://vision.gel.ulaval.ca/~jflalonde/publications/projects/deepIndoorLight/index.html)

---

## 감사의 글

이 코드는 [StyleGAN2-ada-pytorch](https://github.com/NVlabs/stylegan2-ada-pytorch), [PTI](https://github.com/danielroich/PTI), [skylibs](https://github.com/soravux/skylibs) 코드베이스를 기반으로 합니다. 초해상도에 [SwinIR](https://github.com/JingyunLiang/SwinIR)(Apache-2.0)을 사용합니다.
