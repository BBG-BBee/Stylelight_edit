# 구현 결과 보고서

이 문서는 현재 코드의 구성과 검증 상태를 정리합니다. 초기 구현을 감사한 결과, 당시 코드는 Stage 1과 Stage 2 모두 학습을 시작할 수 없었고 추론 결과도 물리적으로 틀렸습니다. 이를 고친 뒤의 상태입니다.

---

## 1. 감사에서 발견해 고친 문제

| 영역 | 문제 | 조치 |
|------|------|------|
| Stage 1 | G 해상도 128 고정으로 첫 스텝 크래시 | 데이터셋 해상도를 사용 |
| Stage 1 | S2R-HDR은 파노라마가 아님 | Structured3D, Realsee3D, 실사 HDR로 교체 |
| Stage 1 | G 초기 출력의 47~75%가 음수, fake만 D 입력에서 잘림 | 합산 후 softplus, real과 fake에 같은 로그 도메인 |
| Stage 2 | 호출 즉시 `TypeError`, 어댑터와 손실이 학습에 연결 안 됨 | `Stage2Loss`, 어댑터 전용 옵티마이저로 재작성 |
| Stage 2 | L_phys의 예측-정답 짝이 없음 | inversion 사전 계산 |
| 손실 | `pu21.py`가 공식 PU21이 아님 | 공식 `banding_glare` 수식으로 교체 |
| 추론 | fisheye 평균 각도 오차 76.6° | 등거리 투영으로 재작성 |
| 추론 | `.hdr`에 179 계수 누락, fisheye Ev 오계산 | `write_radiance_hdr`, 입체각 가중치 수정 |
| 추론 | NFoV 배치의 bbox 안 5.5%가 구멍인데 0 cd/m² 정답으로 손실에 포함 | inverse mapping |
| 추론 | SwinIR 미동작, TTA 미연결 | 공식 코드 벤더링, `inference/tta.py` |
| 환경 | torch 2.1 + CUDA 12.1에는 `sm_120`이 없음 | torch 2.7.1 + CUDA 12.8, 호환 수정 |

수정 후 스모크에서 추가로 드러나 고친 문제입니다. 셋째와 넷째는 짧은 스텝의 스모크에서는 보이지 않았고, 실제 스텝 수(450+100)로 돌려서야 나타났습니다.

| 영역 | 문제 | 조치 |
|------|------|------|
| 학습 | torch 2.7에서 옵티마이저 `betas` 혼합 타입 오류 | 실수로 변환 |
| 데이터 | WSL `/mnt` 대용량 읽기에서 ENOMEM | 읽기 크기를 줄여 재시도 |
| 추론 | 450스텝에서 w가 W 평균에서 멀어져 ΔEv가 커지고(시드 4개 평균 43.6%), 드물게 입력 밖 휘도가 무너짐 | w와 W 평균의 거리를 `w_std` 이내로 제한 (28.9%), `--w_radius` |
| 추론 | 입력만 보고 튜닝하면 입력 밖이 무너지고, VGG를 함께 쓰면 G 출력 전체가 0이 됨 | 입력 밖을 튜닝 전 출력에 묶고 VGG 노출을 통일, 기본값을 `--tune none`으로 변경 |
| 입출력 | `.hdr` 읽기가 저장의 역변환이 아니어서 따뜻한 색에서 휘도가 약 5% 낮게 읽힘 | 읽기에 역변환 적용 (`match_luminance=False`로 파일 원값 확인 가능) |
| 평가 | 시드가 없고, GPU 연산의 미세한 차이가 Adam을 거치며 커져 같은 시드에서도 log s가 약 0.1까지 달라짐 | 이미지와 뷰별 시드, `cudnn.deterministic` (속도 차이 없음) |

---

## 2. 현재 구성

| 경로 | 파일 |
|------|------|
| 데이터 | `data_preprocessing/prepare_stage1.py`, `prepare_datasets.py`, `data_splits/` |
| 공통 | `utils/hdr_utils.py`, `training/tonemapping.py`, `training/pu21.py`, `training/dtam.py` |
| Stage 1 | `train_stage1.py`, `training/dataset.py`(`HDRMixedDataset`), `training/networks.py`, `training/loss.py`(`StyleGAN2Loss`), `training/training_loop.py` |
| Stage 2 | `precompute_inversion.py`, `train_stage2.py`, `training/projectors/w_projector.py`, `training/s2r_adapter.py`, `training/dataset.py`(`InversionPairDataset`), `training/loss.py`(`Stage2Loss`) |
| 추론 | `inference/validation_pipeline.py`, `inference/super_resolution.py`, `inference/network_swinir.py`, `inference/tta.py`, `training/tta_augment.py` |
| 평가 | `evaluate_physical.py`, `metrics/physical_metrics.py`, `metrics/metric_main.py`(`physval`, `fid10k_full`) |
| 진입점 | `test_lighting.py`, `training/coaches/my_coach.py` (파이프라인의 얇은 래퍼) |
| 테스트 | `tests/` |

**삭제한 경로:** `train.py`, `docs/train-help.txt`, `Stage2TrainingLoop`, `load_stage1_checkpoint`, `create_stage2_generator`, S2R-HDR 전처리, `ToRGBLayerHDR`, `S2RAdapterLinear`, LDR 판별자.

**그대로 둔 경로:** `training/coaches/base_coach.py`, `base_editor.py`, `my_editor.py`는 LDR 전용 조명 편집 경로로, 원래 HDR 모델에서 동작하지 않았고 지금도 쓰이지 않습니다. `evaluation/`의 Blender 렌더링과 `PTI_utils/StyleCLIP`은 외부 의존성(bpy, tensorflow 등)이 필요한 원본 부속 코드로, 시험하지 않았습니다.

---

## 3. 검증 상태

RTX 4070 Laptop(8GB), WSL 메모리 7GB, torch 2.7.1+cu128에서 실행한 결과입니다. "소형 G"는 128×256에서 2 kimg만 학습한 체크포인트입니다. 경로가 동작하는지 보는 시험이므로, 수치는 모델 성능을 뜻하지 않습니다.

### 3.1 자동 테스트

| 범위 | 결과 |
|------|------|
| CPU (`pytest tests`, SwinIR 실제 가중치 포함) | 195개 통과, 5개 건너뜀 (GPU 전용) |
| GPU (`tests/test_gpu.py`) | 5개 통과: 아키텍처 지원, grid_sample 2차 미분, TorchScript VGG, inversion 재현성, 512×1024 1스텝(R1, PL) |

### 3.2 계획의 완료 기준

| 단계 | 기준 | 결과 |
|------|------|------|
| 환경 | 전 모듈 import | 일부 미달. 학습, 추론, 평가 경로를 포함해 124개 통과. 원본 부속 코드 67개는 외부 의존성(tensorflow, bpy, vtk, dlib, pyshtools 등)이 없거나 경로가 고정돼 실패합니다. 이 코드는 학습과 추론에 쓰지 않습니다. `evaluation/util.py`의 채널 오타도 고쳤지만 vtk가 없어 실행해 보지 못했습니다 |
| 환경 | 4070에서 512×1024 1스텝 | 통과. 피크가 9.14GB로 VRAM을 넘어 단계별 6~41초 걸렸습니다 |
| Stage 1 | 256×512 스모크, 휘도 분포 | 통과. 1 kimg에서 fake 휘도 중앙값 9.7~11.0, negative 0. 데이터는 Realsee 파일럿 50장(sRGB 역변환)과 실사 대용 Laval 5장입니다 |
| Stage 1 | 재개 | 통과. 128×256에서 확인했습니다 |
| Stage 2 | 비어댑터 파라미터 변화 0 | 통과. 96개 중 0개 |
| Stage 2 | 병합 오차 1e-4 이하 | 통과. 1.79e-5 |
| Stage 2 | L_phys 감소 | **기본 가중치에서 미달.** 1 kimg 뒤 G_ema 기준 train 0.1698 → 0.1689, val 0.1017 → 0.1026으로 변화가 없습니다 |
| 추론 | NFoV에서 fisheye `.hdr`까지 | 통과. `.exr`, `.hdr`, 랜덤 생성, TTA, `VIEW` 헤더 확인 |
| 평가 | 평가 CSV | 통과. `metrics.csv`, `summary.json`, `pred/`, `gt/`, `run_evalglare.sh` 생성 |

L_phys 경로 자체는 동작합니다. 어댑터를 300스텝 학습시키면 L_phys만 쓸 때 train이 0.2054에서 평균 0.1601로 줄었습니다. 기본 가중치에서는 첫 스텝의 어댑터 gradient가 L_GAN 5.31, L_phys 0.126으로 약 42배 차이 나고, L_phys가 평균 0.2266으로 오히려 늘었습니다. 학습률을 2e-4로 낮춰도 같았습니다. D가 12장을 암기하는 극단적 조건이라 기본값은 바꾸지 않았고, [학습 가이드](../training/guide.md) 6.5절에 본 학습 전 필수 파일럿으로 넣었습니다.

### 3.3 그 밖의 측정

| 항목 | 결과 |
|------|------|
| 출력 경로의 Ev (Laval test 20장×4방향, n=80) | fisheye 메모리에서 중앙값 0.00%, 95백분위 0.12%. `.hdr` 왕복 후 중앙값 −0.40%, 95백분위 0.52%, 최대 0.88% |
| 입력 왕복 휘도 | 따뜻한 색 이미지에서 `.hdr` 쓰고 읽은 Rec.709 휘도 비 중앙값 0.9952 (수정 전 0.9501) |
| inversion 복원 | G가 직접 만든 이미지를 입력하면 ΔEv 2.0~2.4% |
| 재현성 | `evaluate_physical.py`를 두 번 실행한 `metrics.csv`와 `.hdr`이 바이트까지 동일. 해상도 128, 256, 512의 inversion은 첫 실행부터 비트까지 동일 |
| 시드 변동 | 소형 G, 8장, 시드 4개에서 ΔEv 절댓값 중앙값 26.0~33.6% |
| 512×1024 inversion | 장당 0.15초/스텝, 장당 메모리 약 1.65GB. 배치를 늘려도 장당 시간은 줄지 않음 |
| SwinIR | 512→1024 3.3초, 2.66GB. 비교 결과는 [학습 가이드](../training/guide.md) 7.1절 |
| Realsee3D 선별 | 25,000개, 9,000개 씬 전부 포함. 실제 ZIP에서 JPG 추출 확인 |
| Laval 분할 | train 1,896, val 100, test 310 (test_selected 284는 test의 부분집합). 앵커 A = 11.99 cd/m² |

### 3.4 학습 전에 판단할 것

- **DTAM의 전제:** 전이 구간(300~1,000 cd/m²)의 Ev 기여는 Laval에서 중앙값 4.0%였고, 대부분이라는 초기 가정과 다릅니다. 파라미터는 바꾸지 않았습니다. 학습 후 DGP 등급 기여를 보고 판단해야 합니다.
- **스냅샷 선택:** 소형 G에서 L_phys와 ΔEv는 함께 움직이지 않았습니다. 스냅샷은 `physval_delta_ev`로 고르세요.
- **pseudo-HDR 하이라이트:** sRGB 역변환은 파일럿 게이트에 걸렸습니다. 역톤매핑 결과가 게이트를 통과하는지 먼저 확인해야 합니다.

### 3.5 확인하지 못한 항목

- 5090 실행과 처리량, 다중 GPU 경로
- 실제 Stage 1 G의 inversion 품질과 어댑터 보정의 일반화
- 실제 G에서의 손실 가중치, 적정 `--w_radius`, 튜닝과 TTA의 효과, SwinIR와 bicubic의 우열
- evalglare 실행 (로컬 미설치. 헤더와 값만 시험)
- Structured3D, Poly Haven 실데이터 형식, Laval 단위의 공식 확인
