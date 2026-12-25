# CLI 레퍼런스

학습과 추론에 쓰는 명령어를 단계별로 정리합니다. 실행 순서는 [학습 가이드](guide.md)를 참조하세요.

저장소 코드를 실행할 때는 `python -B`를 권장합니다. `__pycache__`가 git에 추적되고 있어 변경으로 잡히기 때문입니다.

---

## 1. Laval 전처리

```bash
# 512×1024 EXR로 변환
python data_preprocessing/prepare_datasets.py --dataset laval --input_dir <원본> --output_dir <출력>

# 유효성 검사
python data_preprocessing/prepare_datasets.py --dataset validate --input_dir <Laval>

# 분할 생성 (저장소에 data_splits/laval_split.json이 있으므로 보통 불필요)
python data_preprocessing/prepare_datasets.py --dataset laval_split --input_dir <Laval> --output_json data_splits/laval_split.json
```

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--dataset` | `laval`, `validate`, `laval_split` | **필수** |
| `--input_dir` | 입력 디렉토리 | **필수** |
| `--output_dir` | 출력 디렉토리 | - |
| `--output_json` | 분할 파일 경로 (`laval_split`) | - |
| `--height`, `--width` | 목표 크기 | 512, 1024 |

---

## 2. Stage 1 데이터

`data_preprocessing/prepare_stage1.py`의 하위 명령입니다. 전체 흐름은 [Stage 1 데이터 준비](data-stage1.md)를 참조하세요.

### select-realsee

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--zip_glob` | 분할 ZIP 파트 경로 패턴 | **필수** |
| `--out` | 출력 CSV. 중단되면 `<out>.partial.jsonl`에서 이어집니다 | **필수** |
| `--target` | 선택 수 | 25000 |
| `--per_scene_cap` | 씬당 후보 수 | 6 |
| `--max_scenes` | 파일럿용 씬 수 | 전체 |

### extract-realsee

| 옵션 | 설명 |
|------|------|
| `--selection` | `select-realsee` 출력 CSV (**필수**) |
| `--zip_glob` | 분할 ZIP 파트 경로 패턴 (**필수**) |
| `--out` | JPG 출력 디렉토리 (**필수**) |

### select-structured3d

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--root` | Structured3D 루트 | **필수** |
| `--out` | 출력 CSV (`--check`가 아니면 필수) | - |
| `--target` | 선택 수 | 12000 |
| `--config`, `--lighting` | 렌더링 구성과 조명 | full, rawlight |
| `--check` | 첫 10씬의 매핑률과 유형 분포만 출력 | False |
| `--force` | 매핑률이 낮아도 계속 | False |
| `--seed` | 랜덤 시드 | 0 |

### ingest

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--raw_root` | 변환 결과 루트 | **필수** |
| `--laval_root` | Laval 512×1024 디렉토리 | **필수** |
| `--laval_split` | Laval 분할 JSON | **필수** |
| `--out_root` | 출력 루트 | **필수** |
| `--selection_dir` | 선별 CSV 디렉토리 (선별 일치 검사) | - |
| `--ldr_root` | 원본 LDR 루트 (감마 인코딩 검사) | - |
| `--res` | 출력 높이 | 512 |
| `--pilot` | 소스별 N장만 처리 | 전체 |
| `--force` | 게이트 실패에도 manifest 생성 | False |

---

## 3. Stage 1 학습

```bash
python train_stage1.py --data stage1_root --outdir training-runs-stage1 --batch 16 --batch-gpu 8
```

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--data` | `ingest` 출력 경로 | **필수** |
| `--outdir` | 출력 디렉토리 | **필수** |
| `--gpus` | GPU 개수 (2의 거듭제곱) | 1 |
| `--res` | 출력 높이. 너비는 2배 | 512 |
| `--output_scale` | G 출력 배율 | 10 |
| `--kimg` | 학습 기간 | 10000 |
| `--batch` | 배치 크기 | `max(2, 8 // gpus)` |
| `--batch-gpu` | GPU당 마이크로배치. `batch / (batch_gpu × gpus)` 스텝 누적 | `batch // gpus` |
| `--gamma` | R1 gamma | `0.0002 × H × W / batch` |
| `--shares` | 소스별 비중 | `structured3d=0.33,realsee=0.60,real=0.07` |
| `--tilt_prob` | 기울기 증강 확률 | 0.5 |
| `--mirror/--no-mirror` | x-flip 증강 | True |
| `--subset` | N개 항목만 사용 | 전체 |
| `--snap` | 스냅샷 간격 (ticks, 1 tick = 4 kimg) | 100 |
| `--metrics` | 메트릭 목록 또는 `none` | none |
| `--seed` | 랜덤 시드 | 0 |
| `--resume` | 스냅샷에서 재개 | - |
| `--workers` | DataLoader 워커 수 | 4 |
| `--nobench` | cuDNN 벤치마킹 비활성화 | False |
| `--allow-tf32` | TF32 허용 | False |
| `-n, --dry-run` | 설정만 출력하고 종료 | False |

`--aug`, `--target`, `--augpipe`는 제거했습니다. 판별자 증강의 색과 스케일 변환이 증강 원칙과 충돌하기 때문입니다.

---

## 4. Inversion 짝 계산

```bash
python precompute_inversion.py --stage1_ckpt stage1.pkl --data <Laval> \
    --split data_splits/laval_split.json --outdir pairs
```

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--stage1_ckpt` | Stage 1 스냅샷 | **필수** |
| `--data` | Laval 512×1024 디렉토리 | **필수** |
| `--split` | 분할 JSON | **필수** |
| `--outdir` | 출력 디렉토리 | **필수** |
| `--subsets` | 계산할 분할 | train,val |
| `--batch` | 배치 크기. 장당 메모리 약 1.65GB | 8 |
| `--steps` | 최적화 스텝 | 300 |
| `--yaw_search` | 시도할 yaw 수 | 1 |
| `--restarts` | w 초기값 재시작 수 | 1 |
| `--limit` | 파일럿용 이미지 수 | 전체 |
| `--lambda_struct` | 구조 손실 가중치 | 1.0 |
| `--exposure_align/--no-exposure_align` | 이미지별 노출 정렬 | True |
| `--seed` | 랜덤 시드. 같은 장비와 버전에서 결과를 재현합니다 | 0 |

---

## 5. Stage 2 학습

```bash
python train_stage2.py --stage1_ckpt stage1.pkl --data <Laval> --pairs pairs/pairs.npz \
    --split data_splits/laval_split.json --outdir training-runs-stage2 --batch 8 --batch-gpu 4
```

**필수 옵션**

| 옵션 | 설명 |
|------|------|
| `--stage1_ckpt` | Stage 1 스냅샷 |
| `--data` | Laval 512×1024 디렉토리 |
| `--pairs` | `precompute_inversion.py` 결과 `pairs.npz` |
| `--split` | Laval 분할 JSON |
| `--outdir` | 출력 디렉토리 |

**데이터와 정렬**

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--exposure_align/--no-exposure_align` | 이미지별 노출 정렬. 짝 계산 때와 같아야 합니다 | True |
| `--pair_drop_worst` | L_phys가 큰 짝을 제외할 비율 | 0 |
| `--tilt_prob` | D용 실제 이미지의 기울기 증강 확률 | 0.5 |
| `--subset` | N개 항목만 사용 | 전체 |

**S2R-Adapter**

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--adapter_r1` | 전송 브랜치 1 rank | 1 |
| `--adapter_r2` | 전송 브랜치 2 rank | 128 |
| `--init_scale1`, `--init_scale2` | 스케일 초기값 | 1.0 |
| `--learn_scales` | 스케일도 학습 | False |

**DTAM**

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--dtam_t_onset` | T_onset (cd/m²) | 300 |
| `--dtam_t_peak` | T_peak (cd/m²) | 1000 |
| `--dtam_alpha` | 가중치 증폭 계수 | 9.0 |
| `--dtam_gamma` | 곡률 | 2.0 |

**손실 가중치**

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--lambda_phys` | L_phys | 1.0 |
| `--lambda_consist` | L_consist | 0.5 |
| `--lambda_gan` | L_GAN | 1.0 |

**학습과 성능**

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--gpus` | GPU 개수 (2의 거듭제곱) | 1 |
| `--kimg` | 학습 기간 | 1000 |
| `--batch` | 배치 크기 | `max(2, 8 // gpus)` |
| `--batch-gpu` | GPU당 마이크로배치 | `batch // gpus` |
| `--gamma` | R1 gamma | `0.0002 × H × W / batch` |
| `--freezed` | 고정할 D 앞쪽 레이어 수 (Freeze-D) | 0 |
| `--snap` | 스냅샷 간격 (ticks) | 25 |
| `--metrics` | 메트릭 목록 또는 `none` | physval |
| `--seed` | 랜덤 시드 | 0 |
| `--resume` | Stage 2 스냅샷에서 재개 | - |
| `--workers` | DataLoader 워커 수 | 4 |
| `--nobench`, `--allow-tf32` | 성능 옵션 | False |
| `-n, --dry-run` | 설정만 출력하고 종료 | False |

---

## 6. 추론

```bash
python inference/validation_pipeline.py --checkpoint stage2.pkl --input nfov.exr --focal_mm 23 \
    --sr swinir --sr_model 001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth --output fisheye.hdr
```

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--checkpoint` | 스냅샷 | **필수** |
| `--input` | NFoV HDR (.exr, .hdr). 없으면 랜덤 생성(상대값) | - |
| `--output` | 출력 HDR | output_fisheye.hdr |
| `--focal_mm` | 초점거리 (mm, 풀프레임 환산). 없으면 대화형 입력 | - |
| `--vfov` | 수직 화각 (°). `--focal_mm`보다 우선 | - |
| `--az`, `--el`, `--roll` | 카메라 방향 (°, +오른쪽, +위, +시계) | 0 |
| `--inv_steps` | Inversion 스텝 | 450 |
| `--w_radius` | w와 W 평균의 거리 상한 (`w_std` 단위). 큰 값이면 제약 없음 | 1.0 |
| `--tune` | 입력에 맞춘 튜닝 (`none`, `adapter`, `all`). 어댑터가 없으면 `adapter`는 `none`이 됩니다 | none |
| `--tune_steps` | 튜닝 스텝 | 100 |
| `--tta` | Test-Time Adaptation (새 도메인 전용) | False |
| `--sr` | `swinir`, `bicubic`, `none` | swinir |
| `--sr_model` | SwinIR 가중치 (`--sr swinir`일 때 필수) | - |
| `--save_intermediate` | 파노라마, 크롭, 업스케일을 EXR로 저장 (VIEW 없음) | False |
| `--truncation` | 랜덤 생성의 truncation psi | 0.7 |
| `--seed` | 랜덤 시드. 지정하면 같은 장비와 버전에서 결과를 재현합니다 | - |
| `--device` | 디바이스 | cuda |

SwinIR 가중치: `https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth`

---

## 7. 평가

```bash
python evaluate_physical.py --checkpoint stage2.pkl --data <Laval> \
    --split data_splits/laval_split.json --subset test --outdir eval --sr_model <pth>

# evalglare 결과 집계
python evaluate_physical.py --outdir eval --dgp_csv eval/dgp.csv
```

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--outdir` | 출력 디렉토리. 같은 경로로 다시 실행하면 이어서 계산 | **필수** |
| `--checkpoint` | 스냅샷 | 평가 시 필수 |
| `--data` | Laval 디렉토리 | 평가 시 필수 |
| `--split` | 분할 JSON | 평가 시 필수 |
| `--subset` | 평가 분할 | test |
| `--vfov` | 수직 화각 (°) | 55.1 |
| `--views` | 이미지당 시선 방향 수 | 4 |
| `--seed` | 랜덤 시드. 이미지와 방향별로 고정하므로 체크포인트끼리 같은 난수로 비교하고, 같은 장비와 버전에서 결과를 재현합니다 | 0 |
| `--sr`, `--sr_model` | 초해상도 | swinir, - |
| `--inv_steps`, `--w_radius`, `--tune`, `--tune_steps`, `--tta` | 추론과 같음 | 450, 1.0, none, 100, False |
| `--limit` | 이미지 수 제한 | 전체 |
| `--dgp_csv` | `name,dgp_pred,dgp_gt` CSV. 지정하면 등급 정확도만 집계 | - |

---

## 8. 설정 확인과 테스트

```bash
# 학습 옵션만 출력
python train_stage1.py --data stage1_root --outdir runs --batch 16 --batch-gpu 8 -n

# 테스트 (소형 네트워크. GPU가 없으면 tests/test_gpu.py는 건너뜁니다)
python -B -m pytest tests -q

# GPU 확인만 (단계별 시간과 메모리 출력)
python -B -m pytest tests/test_gpu.py -q -s

# 실제 SwinIR 가중치 포함
SWINIR_WEIGHTS=<pth> python -B -m pytest tests/test_sr.py -q
```
