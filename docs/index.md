# StyleLight HDR 파노라마 생성

**물리적 정합성 기반 HDR 파노라마 생성 모델 문서**

---

## 프로젝트 개요

23mm 렌즈(변경 가능)의 **단일 NFoV HDR 이미지**로부터 **360° HDR 파노라마를 추정**하고 전방 **180°를 원형어안 HDR**로 출력합니다. 입력 영역은 측정값을 따르고, 입력 밖은 모델 예측입니다.

### 핵심 목표

| 목표 | 설명 | 지표 |
|------|------|------|
| **DGP 정합성** | 주광 눈부심 확률 계산에 필요한 휘도 정합성 향상 | DGP 등급 정확도 |
| **전이 구간 복원** | 300~1000 cd/m² 구간 복원 | RMSE_trans |
| **수직 조도 정확도** | Ev 오차율 최소화 | < 10% (기준 오차 34.5~38.9%) |

### 주요 기술

| 기술 | 설명 |
|------|------|
| **2-Stage 학습** | 합성 pseudo-HDR + 실사 HDR(구조) → Laval(물리 보정) |
| **노출 정렬** | 입력 측정값 기준 이미지별 스케일 `s × G(w)` |
| **S2R-Adapter** | 2-브랜치 도메인 적응 구조 (r1=1, r2=128) |
| **DTAM** | 이중 임계값 적응형 마스킹 |
| **Full FP32** | 높은 동적 범위를 위한 정밀도 유지 |

---

## 문서 안내

### 시작하기

| 문서 | 설명 |
|------|------|
| [프로젝트 소개](getting-started/overview.md) | StyleLight 배경 및 현재 프로젝트 목표 |
| [환경 설정](getting-started/installation.md) | torch 2.7.1 + CUDA 12.8 환경 구성 (Linux/WSL2) |

### 학습 가이드

| 문서 | 설명 |
|------|------|
| [학습 실행](training/guide.md) | 전체 흐름, 클라우드 확인 목록, 한계 |
| [Stage 1 데이터](training/data-stage1.md) | 선별, 변환 입력 규격, 검증 게이트 |
| [CLI 레퍼런스](training/cli-reference.md) | 모든 명령어 옵션 |

### 구현

| 문서 | 설명 |
|------|------|
| [구현 계획](implementation/plan.md) | 초기 계획 (이력) |
| [구현 결과](implementation/result.md) | 현재 구현과 검증 결과 |

### 기술 문서

| 문서 | 설명 |
|------|------|
| [S2R-Adapter](technical/s2r-adapter.md) | 2-브랜치 도메인 적응, 스케일 학습, TTA |
| [DTAM 이론](technical/dtam.md) | 이중 임계값 적응형 마스킹 수식 및 원리 |
| [마일스톤](technical/milestones.md) | 프로젝트 목표 및 단계별 정의 |
| [통합 보고서](technical/integrated-report.md) | 이론, 아키텍처, 로드맵 통합 (Single Source of Truth) |

---

## 빠른 시작

### 1. 환경 설정

```bash
conda create -n stylelight_cu128 python=3.10
conda activate stylelight_cu128
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### 2. Stage 1 학습 (구조 학습)

pseudo-HDR 변환과 `ingest`는 [Stage 1 데이터](training/data-stage1.md)를 따릅니다.

```bash
python train_stage1.py --data stage1_root --outdir training-runs-stage1 --batch 16 --batch-gpu 8
```

### 3. Stage 2 학습 (물리 보정)

```bash
python precompute_inversion.py --stage1_ckpt stage1.pkl --data <Laval> \
    --split data_splits/laval_split.json --outdir pairs

python train_stage2.py --stage1_ckpt stage1.pkl --data <Laval> --pairs pairs/pairs.npz \
    --split data_splits/laval_split.json --outdir training-runs-stage2 --batch 8 --batch-gpu 4
```

### 4. 추론과 평가

```bash
python inference/validation_pipeline.py --checkpoint stage2.pkl --input nfov.exr --focal_mm 23 \
    --sr swinir --sr_model <pth> --output fisheye.hdr

python evaluate_physical.py --checkpoint stage2.pkl --data <Laval> \
    --split data_splits/laval_split.json --subset test --outdir eval --sr_model <pth>
```

---

## 파일 구조

```
Stylelight_edit/
├── train_stage1.py              # Stage 1 학습
├── precompute_inversion.py      # Stage 2용 (w, s) 짝 계산
├── train_stage2.py              # Stage 2 학습
├── evaluate_physical.py         # Laval test 평가
├── data_preprocessing/
│   ├── prepare_stage1.py        # 선별, 변환 결과 검증
│   └── prepare_datasets.py      # Laval 전처리, 분할
├── data_splits/                 # Laval 분할, 선별 목록
├── training/
│   ├── dataset.py               # HDRMixedDataset, InversionPairDataset
│   ├── loss.py                  # StyleGAN2Loss, Stage2Loss, PhysicalLoss, ConsistencyLoss
│   ├── networks.py              # G 출력 헤드
│   ├── dtam.py                  # DTAM 가중치 함수
│   ├── pu21.py                  # 공식 PU21 인코딩
│   ├── s2r_adapter.py           # S2R-Adapter, 불확실성 스케일 조절
│   ├── tta_augment.py           # TTA 증강
│   ├── projectors/w_projector.py # HDR inversion, 튜닝
│   └── coaches/my_coach.py      # 추론 파이프라인의 얇은 진입점
├── inference/
│   ├── validation_pipeline.py   # NFoV → fisheye HDR
│   ├── super_resolution.py      # SwinIR, 에너지 역투영
│   ├── network_swinir.py        # SwinIR 공식 코드 (Apache-2.0)
│   └── tta.py                   # Test-Time Adaptation
├── metrics/physical_metrics.py  # 물리적 평가 메트릭
├── utils/hdr_utils.py           # HDR 입출력, NFoV/ERP 기하
└── tests/                       # pytest
```

---

## 핵심 기술 요약

| 기술 | 목적 | 구현 위치 |
|------|------|-----------|
| **DTAM** | 전이 구간(300~1000 cd/m²)에 높은 학습 가중치 부여 | `training/dtam.py` |
| **PU21** | 물리적 휘도를 지각적으로 균일한 값으로 변환 | `training/pu21.py` |
| **S2R-Adapter** | Stage 1 구조 보존하면서 효율적인 물리 보정 | `training/s2r_adapter.py` |
| **스케일 학습** | `--learn_scales`로 scale1, scale2 학습 (선택) | `training/s2r_adapter.py` |
| **TTA** | 불확실성 기반 동적 스케일 조절 (선택적) | `inference/tta.py` |
| **Softplus** | 비음수 물리적 휘도 출력 보장 | `training/networks.py` |
| **노출 정렬** | 입력 측정값 기준 이미지별 스케일 | `training/projectors/w_projector.py` |
| **Full FP32** | HDR 동적 범위 정밀하게 표현 | `train_stage1.py`, `train_stage2.py` |
