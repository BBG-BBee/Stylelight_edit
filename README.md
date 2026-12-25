# Stylelight_edit

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)

HDR 사진 한 장(23mm, 수직 화각 55.1°)으로 실내 360° HDR 파노라마를 추정해, evalglare로 주광 눈부심 확률(DGP)을 계산할 수 있는 원형어안 Radiance HDR을 만듭니다. [StyleLight (ECCV 2022)](https://style-light.github.io/)를 기반으로, 생성 결과를 시각적 그럴듯함이 아니라 휘도(cd/m²) 기준으로 맞추도록 학습과 추론을 다시 설계했습니다.

> [!IMPORTANT]
> 코드 구현과 로컬 GPU 검증을 마쳤고, 본 학습은 아직 하지 않았습니다. 학습된 가중치와 성능 수치는 없습니다. 자세한 내용은 [프로젝트 상태](#프로젝트-상태)를 참고하세요.

## 목차

- [개요](#개요)
- [설계](#설계)
- [프로젝트 상태](#프로젝트-상태)
- [시작하기](#시작하기)
- [사용법](#사용법)
- [프로젝트 구조](#프로젝트-구조)
- [문서](#문서)
- [한계](#한계)
- [인용](#인용)
- [감사의 글](#감사의-글)
- [라이선스](#라이선스)

## 개요

### 목적

실내 눈부심 평가(DGP)에는 시야 전체의 절대 휘도가 필요하고, 보통은 HDR 어안 촬영 장비가 있어야 합니다. 이 프로젝트는 일반 카메라로 찍은 HDR 사진 한 장으로 그 입력을 대신하는 것을 목표로 합니다.

| 목표 | 지표 | 목표치 |
|------|------|--------|
| 수직 조도 정확도 | ΔEv (예측과 정답의 수직 조도 상대 오차) | 10% 미만 |
| 전이 구간 복원 | 300~1,000 cd/m² 구간의 RMSE | 최소화 |
| 눈부심 등급 | DGP 등급 정확도 | 최대화 |

입력 영역은 측정값을 그대로 쓰고, 입력 밖은 모델이 예측합니다. Laval 데이터에서 55.1° 입력이 담는 Ev는 중앙값 25%이므로, 입력 밖의 절대 휘도는 보장할 수 없습니다.

### 원본 StyleLight와의 차이

| 항목 | StyleLight | 이 프로젝트 |
|------|------------|-------------|
| 입력 | LDR 사진 | HDR 사진 (cd/m²) |
| 출력 | 조명 추정과 편집용 HDR 파노라마 | 절대 휘도 파노라마와 evalglare용 원형어안 `.hdr` |
| 휘도 기준 | 상대값 | 입력 실측으로 구한 이미지별 노출 배율 `s × G(w)` |
| 생성기와 판별자 | LDR, HDR 판별자 2개 | HDR 판별자 1개. 판별자는 로그 도메인 입력 |
| 학습 | Laval | Stage 1 합성 pseudo-HDR과 실사 HDR(구조), Stage 2 Laval(물리 보정) |
| 역투영 | LDR 브랜치의 Focal-Masked GAN Inversion | HDR 직접 inversion과 노출 정렬 |
| 정밀도 | 혼합 정밀도 (기본값) | Full FP32 |

원본의 LDR 조명 편집 경로는 HDR 모델에서 동작하지 않아 쓰지 않습니다.

## 설계

### 전체 흐름

```mermaid
flowchart LR
    S["합성 LDR 파노라마<br/>Structured3D, Realsee3D"] -->|사용자 역톤매핑| P["pseudo-HDR"]
    P --> S1["Stage 1<br/>구조 학습"]
    R["실사 HDR<br/>Poly Haven, ambientCG"] --> S1
    S1 --> I["Inversion 짝 계산<br/>Laval 이미지마다 w, s"]
    L["Laval HDR<br/>2,306장"] --> I
    I --> S2["Stage 2<br/>물리 보정, S2R-Adapter"]
    L --> S2
    S2 --> F["추론<br/>NFoV HDR에서 fisheye .hdr"]
    F --> E["evalglare<br/>DGP"]
```

### Stage 1: 구조 학습

랜덤 latent에서 512×1024 등장방형(ERP) HDR 파노라마를 생성하도록 StyleGAN2-ADA를 학습합니다. 천장과 바닥 구조를 배우려면 완전한 파노라마가 필요하므로, 합성 LDR 파노라마를 pseudo-HDR로 변환해 주력으로 쓰고 실사 HDR을 소량 섞습니다.

| 소스 | 사용량 | 선별 | 학습 비중 |
|------|--------|------|-----------|
| Structured3D | ~12,000 | 방 유형 균등 | 33% |
| Realsee3D (합성만) | ~25,000 | depth 기반 최원점 샘플링(FPS) | 60% |
| Poly Haven, ambientCG 실사 HDR | ~50장을 yaw 12 × flip 2로 ~1,200개 | 수동 | 7% |

- **G 출력:** ToRGB를 모두 선형으로 합산한 뒤 `output_scale × softplus`를 한 번 적용해 음수 휘도를 막습니다.
- **D 입력:** real과 fake 모두 `log1p(L)/log1p(1e4)×2−1`로 바꿔 넣고, R1과 Path Length 정규화도 이 도메인에서 계산합니다.
- **손실:** GAN, R1, Path Length. 랜덤 latent에는 정답 짝이 없으므로 재구성 손실은 쓰지 않습니다.
- **증강:** 손으로 찍은 입력의 흔들림에 대비한 elevation, roll 기울기(확률 0.5). 노출 스케일링은 실사 HDR에만 적용합니다.

### Stage 2: 물리 보정

Laval 실측 HDR로 휘도를 보정합니다. 랜덤 latent에는 정답이 없으므로, Laval 이미지마다 Stage 1 G에서 `(w, s)`를 미리 inversion으로 구해 예측과 정답의 짝을 만듭니다.

$$\mathcal{L} = \mathcal{L}_{phys} + 0.5\,\mathcal{L}_{consist} + \lambda_{GAN}\,\mathcal{L}_{GAN}$$

$$\mathcal{L}_{phys} = \frac{\sum_{valid} \sin\theta \cdot W_{DTAM}(Y_{gt}) \cdot \left|PU21(s\,Y_{pred}) - PU21(Y_{gt})\right|}{\sum_{valid} \sin\theta}$$

- **PU21:** 휘도를 지각적으로 균일한 값으로 바꾸는 공식 `banding_glare` 인코딩입니다. 1e4 cd/m² 위는 로그로 외삽합니다.
- **DTAM:** 300~1,000 cd/m² 전이 구간에 높은 가중치를 주는 이중 임계값 마스크입니다.
- **sinθ 가중과 결손 마스크:** ERP의 입체각을 반영하고, Laval 바닥의 값 0 영역(입체각 3.5%)은 손실과 평가에서 뺍니다.
- **L_consist:** 같은 latent에서 Stage 1 G와 현재 G의 구조 차이(톤매핑 후 LPIPS)로 Stage 1의 구조를 보존합니다.
- **S2R-Adapter:** G의 affine 레이어에 2-브랜치 어댑터(r1=1, r2=128)를 넣고 어댑터만 학습합니다. 512×1024에서 전체 파라미터의 7.9%이며, 학습 후 G에 병합할 수 있습니다.

### 추론

1. NFoV HDR 사진을 시선 방향에 맞춰 ERP에 배치합니다(inverse mapping).
2. 입력 영역에 맞는 `w`와 노출 배율 `s`를 inversion으로 찾습니다. `w`는 W 공간 평균에서 일정 반경 안에서만 찾습니다.
3. `s × G(w)`를 생성하고 입력 영역은 실측값으로 덮습니다.
4. 시선 방향 기준 전방 180°를 잘라 SwinIR로 2배 업스케일합니다. 블록별 평균 휘도는 입력과 같게 유지합니다.
5. 등거리 원형어안으로 변환해 `VIEW= -vta -vv 180 -vh 180` 헤더가 있는 Radiance `.hdr`로 저장합니다. evalglare가 읽는 휘도가 내부 휘도와 같도록 179 lm/W와 Radiance 휘도식을 반영합니다.

### 주요 설계 결정

| 결정 | 이유 |
|------|------|
| 이미지별 노출 정렬 `s × G(w)` | Laval의 이미지별 휘도 중앙값은 약 40배 범위로, G가 절대 스케일까지 학습하기 어렵습니다. `s`는 입력 실측에서 구합니다 |
| 로그 도메인 다운스케일 통일 | 기존 Laval 512×1024 데이터가 로그 도메인 리사이즈로 만들어졌기 때문입니다. 선형보다 에너지가 줄어드는 편향은 [한계](#한계)에 적었습니다 |
| pseudo-HDR 변환은 저장소 밖에서 | 역톤매핑 모델 선정은 사용자가 합니다. 저장소는 선별, 입력 규격, 검증 게이트, 혼합 샘플링을 제공합니다 |
| 판별자 증강(ADA) 제거 | 색, 스케일, 회전 증강이 휘도 기준 학습과 충돌합니다 |
| Stage 2 기울기 증강은 D의 real에만 | inversion 짝은 원본 이미지로 계산했기 때문입니다 |

설계 근거와 측정값은 [통합 보고서](docs/technical/integrated-report.md)에 있습니다.

## 프로젝트 상태

| 항목 | 상태 |
|------|------|
| 데이터 도구 | 완료. Realsee3D 선별 결과(25,000개)는 [`data_splits/selection/realsee.csv`](data_splits/selection/realsee.csv)에 있습니다 |
| Stage 1, Stage 2, 추론, 평가 | 구현 완료. RTX 4070 Laptop에서 소형 해상도로 전 경로 확인 |
| 테스트 | CPU 195건 통과, GPU 전용 5건 통과 |
| pseudo-HDR 변환 | 진행 전 (사용자 작업) |
| 본 학습 | 진행 전. RTX 5090(32GB) 클라우드에서 실행 예정 |

로컬 검증 중 기본 손실 가중치에서는 L_phys가 줄지 않았습니다. 덜 학습된 G로 잰 값이므로, Stage 2 본 학습 전에 손실 가중치 파일럿을 해야 합니다([학습 가이드](docs/training/guide.md) 6.5절). 검증 상세는 [구현 결과](docs/implementation/result.md)에 있습니다.

## 시작하기

### 요구 사항

- Linux (WSL2 포함), Python 3.10
- NVIDIA GPU와 CUDA 12.8 빌드 PyTorch. RTX 5090(`sm_120`)은 드라이버 570 이상이 필요합니다
- 본 학습: VRAM 32GB급 GPU. 8GB GPU로는 소형 해상도 시험만 가능합니다

### 설치

```bash
git clone https://github.com/BBG-BBee/Stylelight_edit.git
cd Stylelight_edit
conda create -n stylelight_cu128 python=3.10
conda activate stylelight_cu128
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python setup_diagnoze.py
```

SwinIR 가중치 [`001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth`](https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth)를 받아 두세요. 자세한 내용은 [환경 설정](docs/getting-started/installation.md)을 참고하세요.

### 테스트

```bash
python -B -m pytest tests -q                         # CPU, 소형 네트워크
python -B -m pytest tests/test_gpu.py -q -s          # GPU 확인, 512×1024 1스텝 포함
SWINIR_WEIGHTS=<pth> python -B -m pytest tests/test_sr.py -q
```

### 데이터

| 데이터 | 용도 | 받는 곳 |
|--------|------|---------|
| Laval Indoor HDR (512×1024 EXR 2,306장) | Stage 2, inversion, 평가 | [indoor.hdrdb.com](http://indoor.hdrdb.com/) |
| Structured3D | Stage 1 (pseudo-HDR) | [structured3d-dataset.org](https://structured3d-dataset.org/) |
| Realsee3D 합성 | Stage 1 (pseudo-HDR) | Realsee3D 배포처 |
| Poly Haven, ambientCG | Stage 1 (실사 HDR) | [polyhaven.com](https://polyhaven.com/hdris), [ambientcg.com](https://ambientcg.com/) |

Laval 분할(train 1,896, val 100, test 310)은 [`data_splits/laval_split.json`](data_splits/laval_split.json)에 있습니다. Stage 1 데이터의 선별, 변환 결과 규격, 검증 게이트는 [Stage 1 데이터](docs/training/data-stage1.md)를 따릅니다.

## 사용법

### 1. Stage 1 데이터 준비

```bash
# pseudo-HDR 변환 결과를 raw/ 아래에 둔 뒤, 소스별 100장으로 검증 게이트를 먼저 확인
python data_preprocessing/prepare_stage1.py ingest --raw_root raw --selection_dir data_splits/selection \
    --laval_root <Laval> --laval_split data_splits/laval_split.json --out_root stage1_pilot --pilot 100 --ldr_root ldr
```

게이트를 통과하면 `--pilot` 없이 `--out_root stage1_root`로 전량 처리합니다.

### 2. Stage 1 학습

```bash
python train_stage1.py --data stage1_root --outdir training-runs-stage1 --batch 16 --batch-gpu 8
```

### 3. Inversion 짝 계산

```bash
python precompute_inversion.py --stage1_ckpt stage1.pkl --data <Laval> \
    --split data_splits/laval_split.json --outdir pairs
```

### 4. Stage 2 학습

```bash
python train_stage2.py --stage1_ckpt stage1.pkl --data <Laval> --pairs pairs/pairs.npz \
    --split data_splits/laval_split.json --outdir training-runs-stage2 --batch 8 --batch-gpu 4
```

본 학습 전에 `--lambda_gan` 1.0과 0.1을 짧게 비교하세요. 스냅샷은 `physval_delta_ev`가 낮은 것을 고릅니다.

### 5. 추론

```bash
python inference/validation_pipeline.py --checkpoint stage2.pkl --input nfov.exr --focal_mm 23 \
    --sr swinir --sr_model 001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth --output fisheye.hdr
evalglare -vta -vv 180 -vh 180 fisheye.hdr
```

입력은 cd/m²로 보정된 `.exr` 또는 `.hdr`입니다. 시선 방향은 `--az`, `--el`, `--roll`(도)로 지정합니다.

### 6. 평가

```bash
python evaluate_physical.py --checkpoint stage2.pkl --data <Laval> \
    --split data_splits/laval_split.json --subset test --outdir eval --sr_model <pth>

# evalglare 결과를 name,dgp_pred,dgp_gt CSV로 모은 뒤 DGP 등급 정확도 집계
python evaluate_physical.py --outdir eval --dgp_csv eval/dgp.csv
```

Laval test에서 NFoV 입력을 시뮬레이션하고, `s`를 입력만으로 구해 정답과 비교합니다. 같은 장비와 버전에서는 다시 실행해도 결과가 같습니다. 옵션 전체는 [CLI 레퍼런스](docs/training/cli-reference.md)에 있습니다.

## 프로젝트 구조

```
Stylelight_edit/
├── train_stage1.py              # Stage 1 학습
├── precompute_inversion.py      # Stage 2용 (w, s) 짝 계산
├── train_stage2.py              # Stage 2 학습
├── evaluate_physical.py         # Laval test 평가, DGP 집계
├── data_preprocessing/
│   ├── prepare_stage1.py        # Stage 1 선별, 추출, 변환 결과 검증
│   └── prepare_datasets.py      # Laval 전처리, 분할
├── data_splits/                 # Laval 분할, Realsee3D 선별 결과
├── training/
│   ├── networks.py              # G 출력 헤드, D
│   ├── loss.py                  # StyleGAN2Loss, Stage2Loss, PhysicalLoss, ConsistencyLoss
│   ├── dataset.py               # HDRMixedDataset, InversionPairDataset
│   ├── training_loop.py         # Stage 1/2 공용 학습 루프
│   ├── s2r_adapter.py           # S2R-Adapter
│   ├── dtam.py, pu21.py         # DTAM 가중치, PU21 인코딩
│   └── projectors/w_projector.py # HDR inversion, 노출 정렬
├── inference/
│   ├── validation_pipeline.py   # NFoV HDR에서 fisheye .hdr까지
│   ├── super_resolution.py      # SwinIR, 에너지 역투영
│   └── tta.py                   # Test-Time Adaptation (기본 끔)
├── metrics/physical_metrics.py  # ΔEv, RMSE, PU21-PSNR, DGP
├── utils/hdr_utils.py           # HDR 입출력, NFoV/ERP 기하
├── docs/                        # MkDocs 문서
└── tests/                       # pytest
```

## 문서

문서는 [`docs/`](docs/index.md)에 있고, `pip install mkdocs-material` 후 `mkdocs serve`로 사이트처럼 볼 수 있습니다.

| 문서 | 내용 |
|------|------|
| [환경 설정](docs/getting-started/installation.md) | 환경 구성과 진단 |
| [학습 가이드](docs/training/guide.md) | 전체 흐름, 클라우드 확인 목록, 소요 시간, 한계 |
| [Stage 1 데이터](docs/training/data-stage1.md) | 선별, 변환 결과 규격, 검증 게이트 |
| [CLI 레퍼런스](docs/training/cli-reference.md) | 모든 명령의 옵션 |
| [구현 결과](docs/implementation/result.md) | 감사에서 고친 문제, 검증 상태 |
| [통합 보고서](docs/technical/integrated-report.md) | 이론, 설계, 측정된 한계 |
| [DTAM](docs/technical/dtam.md), [S2R-Adapter](docs/technical/s2r-adapter.md) | 핵심 기법 |

## 한계

- **입력 밖 절대 휘도:** 55.1° 입력이 담는 Ev는 중앙값 25%입니다. 구조 정보 없이 입력과 노출만으로 추정한 기준 오차가 ΔEv 중앙값 34.5~38.9%이며, 모델의 가치는 이 값을 얼마나 줄이는지로 판단해야 합니다.
- **로그 도메인 다운스케일 편향:** 전체 해상도 원본이 있는 56장에서 원본 대비 Ev가 중앙값 −6.34%, 눈부심 구간 에너지 유지율이 0.697(선형 리사이즈는 0.957)이었습니다. 같은 방식으로 만든 정답과 비교하면 ΔEv에 드러나지 않습니다.
- **pseudo-HDR 하이라이트:** Stage 1의 고휘도 표현은 역톤매핑 모델 선택에 크게 좌우됩니다. 단순 sRGB 역변환은 하이라이트 게이트를 통과하지 못했습니다.
- **미확인:** RTX 5090 실행과 처리량, 다중 GPU, evalglare 실행, Structured3D와 Poly Haven 실데이터 형식, Laval 휘도 단위의 공식 확인.

측정값 전체는 [학습 가이드](docs/training/guide.md) 8장에 있습니다.

## 인용

이 저장소는 StyleLight를 기반으로 합니다. 연구에 활용했다면 원본 논문을 인용해 주세요.

```bibtex
@inproceedings{wang2022stylelight,
   author    = {Wang, Guangcong and Yang, Yinuo and Loy, Chen Change and Liu, Ziwei},
   title     = {StyleLight: HDR Panorama Generation for Lighting Estimation and Editing},
   booktitle = {European Conference on Computer Vision (ECCV)},
   year      = {2022},
}
```

## 감사의 글

- [StyleLight](https://style-light.github.io/) (Guangcong Wang, Yinuo Yang, Chen Change Loy, Ziwei Liu)
- [StyleGAN2-ADA](https://github.com/NVlabs/stylegan2-ada-pytorch), [PTI](https://github.com/danielroich/PTI), [skylibs](https://github.com/soravux/skylibs)
- [SwinIR](https://github.com/JingyunLiang/SwinIR): 초해상도 모델과 가중치
- S2R-HDR: S2R-Adapter 구조
- PU21 (Mantiuk, Azimi, 2021): 지각 균일 휘도 인코딩
- [Laval Indoor HDR Dataset](http://vision.gel.ulaval.ca/~jflalonde/publications/projects/deepIndoorLight/index.html) (Gardner et al., 2017)

## 라이선스

- 저장소는 원본 StyleLight의 [MIT 라이선스](LICENSE)를 따릅니다.
- NVIDIA 저작권 표기가 있는 StyleGAN2-ADA 유래 파일은 [NVIDIA Source Code License](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/LICENSE.txt)를 따르며, 비상업적 사용만 허용됩니다.
- `inference/network_swinir.py`는 SwinIR의 Apache-2.0 라이선스를 따릅니다([`inference/LICENSE_SwinIR.txt`](inference/LICENSE_SwinIR.txt)).
