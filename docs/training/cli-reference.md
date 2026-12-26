# CLI 레퍼런스

학습과 추론에 쓰는 명령어를 단계별로 정리합니다. 실행 순서는 [학습 가이드](guide.md)를 참조하세요.

저장소 코드를 실행할 때는 `python -B`를 권장합니다. 저장소에 일부 Python 버전의 `__pycache__`가 추적되고 있기 때문입니다([환경 설정](../getting-started/installation.md)). 아래 명령에서는 생략했습니다.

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
| `--dataset` | 작업 종류. `laval`(512×1024 변환), `validate`(유효성 검사), `laval_split`(분할 생성) | **필수** |
| `--input_dir` | 입력 디렉토리 | **필수** |
| `--output_dir` | 출력 디렉토리 (`laval`일 때 필수) | - |
| `--output_json` | 분할 파일 경로 (`laval_split`일 때 사용) | data_splits/laval_split.json |
| `--height`, `--width` | 목표 크기 | 512, 1024 |

---

## 2. Stage 1 데이터

`data_preprocessing/prepare_stage1.py`의 하위 명령입니다. 전체 흐름은 [Stage 1 데이터 준비](data-stage1.md)를 참조하세요.

```bash
python data_preprocessing/prepare_stage1.py <하위 명령> [옵션]
```

### select-realsee

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--zip_glob` | 분할 ZIP 파트 경로 패턴 | **필수** |
| `--out` | 후보 CSV. 중단되면 `<out>.partial.jsonl`에서 이어집니다 | **필수** |
| `--target` | 고를 후보 수 | 25000 |
| `--per_scene_cap` | 씬당 후보 수 | 6 |
| `--max_scenes` | 파일럿용 씬 수 | 전체 |

### extract-realsee

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--selection` | `select-realsee` 출력 CSV | **필수** |
| `--zip_glob` | 분할 ZIP 파트 경로 패턴 | **필수** |
| `--out` | JPG 출력 디렉토리 | **필수** |

### select-structured3d

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--root` | Structured3D 루트 | **필수** |
| `--out` | 후보 CSV (`--check`가 아니면 필수) | - |
| `--target` | 고를 후보 수. 집마다 방 유형별 1장 규칙으로는 최대 10,457장입니다 | 12000 |
| `--config`, `--lighting` | 렌더링 구성과 조명 | full, rawlight |
| `--corrupted_list` | 제외할 이미지 경로의 JSON 배열. 저장소의 `data_splits/selection/structured3d_corrupted.json`에 손상 26개와 바닥이 없는 183개가 있습니다 | - |
| `--check` | 첫 10씬의 매핑률과 유형 분포만 출력 | False |
| `--force` | 매핑률이 낮아도 계속 | False |
| `--seed` | 랜덤 시드 | 0 |

### select-highlight

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--candidates` | 후보 CSV. 계산한 `sat_up`(위쪽 반구의 포화 영역이 전체 구면에서 차지하는 비율) 열을 여기에 저장합니다 | **필수** |
| `--out` | 변환 대상 CSV | **필수** |
| `--ldr_root` | 원본 LDR이 바로 들어 있는 디렉토리 (Realsee3D는 `ldr/realsee`, Structured3D는 데이터 루트). `sat_up`이 이미 있으면 필요 없습니다 | - |
| `--min_sat` | 남길 최소 `sat_up` (0.0002 = 0.02%) | 0.0002 |
| `--workers` | 읽기 스레드 수 | 8 |

### ingest

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--raw_root` | 변환 결과 루트 | **필수** |
| `--laval_root` | Laval 512×1024 디렉토리 | **필수** |
| `--laval_split` | Laval 분할 JSON | **필수** |
| `--out_root` | 출력 루트 | **필수** |
| `--selection_dir` | 선별 CSV 디렉토리. CSV 3개가 모두 있어야 합니다. 생략하면 선별 일치를 검사하지 않습니다 | - |
| `--ldr_root` | 소스 디렉토리를 담은 상위 디렉토리 (`ldr`). Realsee3D 원본을 `ldr/realsee/<stem>.jpg`에서 찾아 감마 인코딩을 검사합니다 | - |
| `--structured3d_root` | Structured3D 루트. 선별 CSV의 `relpath`로 원본 PNG를 찾아 감마 인코딩을 검사합니다 | - |
| `--res` | 출력 높이 | 512 |
| `--pilot` | 소스별 N장만 처리 | 전체 |
| `--force` | 게이트에 걸려도 manifest 생성. 모든 게이트를 한꺼번에 통과시키므로 실패한 게이트가 하이라이트뿐일 때만 씁니다 | False |

---

## 3. Stage 1 학습

```bash
python train_stage1.py --data stage1_root --outdir training-runs-stage1 \
    --batch 16 --batch-gpu 4 --snap 25
```

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--data` | `ingest` 출력 경로 | **필수** |
| `--outdir` | 출력 디렉토리 | **필수** |
| `--gpus` | GPU 개수. 1만 지원합니다 | 1 |
| `--res` | 출력 높이. 너비는 2배 | 512 |
| `--output_scale` | G 출력 배율 | 10 |
| `--kimg` | 학습 기간. 재개하면 이전 학습량을 포함한 총량입니다 | 10000 |
| `--batch` | 배치 크기 | 8 |
| `--batch-gpu` | 한 번에 GPU에 올리는 장수. `batch / batch_gpu`번 누적합니다. 512×1024에서 8은 계산상 약 24GB이며 아직 재지 않았습니다 | 4 (`--batch`가 4의 배수가 아니면 최대공약수) |
| `--gamma` | R1 정규화 가중치. 학습 초반 D가 발산하면 2배로 올립니다 | `0.0002 × H × W / batch` |
| `--shares` | 소스별 비중. 여기 적은 소스가 데이터에 없으면 시작하지 않습니다. 일부 소스로만 시험할 때는 남은 소스만 적으세요 | `structured3d=0.46,realsee=0.46,real=0.08` |
| `--tilt_prob` | 기울기 증강 확률. 켜면 Stage 2의 `--tilt_prob`도 같은 값으로 맞춰야 합니다 | 0 |
| `--mirror/--no-mirror` | x-flip 증강 | True |
| `--subset` | N개 항목만 사용 | 전체 |
| `--snap` | 스냅샷 간격 (ticks, 1 tick = 4 kimg) | 100 |
| `--metrics` | 메트릭 목록 또는 `none`. FID를 보려면 `fid10k_full` | none |
| `--seed` | 랜덤 시드 | 0 |
| `--resume` | 스냅샷에서 재개 | - |
| `--workers` | DataLoader 워커 수 | 4 |
| `--nobench` | cuDNN 벤치마킹 비활성화 | False |
| `--allow-tf32/--no-allow-tf32` | convolution과 행렬곱을 TF32로 계산. 값은 FP32로 저장합니다 | True |
| `-n, --dry-run` | 설정만 출력하고 종료 | False |

판별자 증강(ADA) 옵션은 없습니다. 색, 스케일, 회전 변환이 휘도와 ERP 기하를 해치기 때문입니다.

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
| `--outdir` | 출력 디렉토리. 이미 계산한 짝은 두고 없는 짝만 더합니다. `--subsets`, `--limit`, `--batch` 외의 옵션이나 체크포인트가 다르면 실행을 거부하므로 새 경로를 씁니다 | **필수** |
| `--subsets` | 계산할 분할 | train,val |
| `--batch` | 배치 크기. 장당 약 1.65GB라 8이면 약 14GB입니다. 8GB GPU에서는 2로 낮춥니다 | 8 |
| `--steps` | 최적화 스텝 | 300 |
| `--yaw_search` | 시도할 yaw 수 | 1 |
| `--restarts` | w 초기값 재시작 수 | 1 |
| `--limit` | 파일럿용 이미지 수 | 전체 |
| `--lambda_struct` | 구조 손실 가중치 | 1.0 |
| `--w_radius` | w와 W 평균의 거리 상한 (`w_std` 단위). 큰 값이면 제한 없음 | 1.0 |
| `--exposure_align/--no-exposure_align` | 이미지별 노출 정렬 | True |
| `--seed` | 랜덤 시드. 같은 장비와 버전에서 결과를 재현합니다 | 0 |

---

## 5. Stage 2 학습

```bash
python train_stage2.py --stage1_ckpt stage1.pkl --data <Laval> --pairs pairs/pairs.npz \
    --split data_splits/laval_split.json --outdir training-runs-stage2 --batch 8 --batch-gpu 4 \
    --lambda_gan <파일럿으로 고른 값>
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
| `--pair_drop_worst` | L_phys가 큰 짝을 제외할 비율 (0~1) | 0 |
| `--tilt_prob` | D용 실제 이미지의 기울기 증강 확률. Stage 1과 같아야 합니다 | 0 |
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
| `--dtam_t_onset` | 가중치가 커지기 시작하는 정답 휘도 (cd/m²) | 300 |
| `--dtam_t_peak` | 가중치가 최대가 되는 정답 휘도 (cd/m²) | 1000 |
| `--dtam_alpha` | 가중치 증폭 계수 | 9.0 |
| `--dtam_gamma` | 두 휘도 사이에서 가중치가 커지는 곡선의 지수 | 2.0 |

**손실 가중치**

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--lambda_phys` | 물리 손실(L_phys) 가중치 | 1.0 |
| `--lambda_consist` | 구조 일관성 손실(L_consist) 가중치. 구조가 변형되면 1.0~2.0으로 올립니다 | 0.5 |
| `--lambda_gan` | 적대적 손실(L_GAN) 가중치. 본 학습 전에 파일럿으로 정합니다 ([학습 가이드](guide.md) 6.5절) | 1.0 |

**학습과 성능**

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--gpus` | GPU 개수. 1만 지원합니다 | 1 |
| `--kimg` | 학습 기간. 재개하면 이전 학습량을 포함한 총량입니다 | 1000 |
| `--batch` | 배치 크기 | 8 |
| `--batch-gpu` | 한 번에 GPU에 올리는 장수 | 4 (`--batch`가 4의 배수가 아니면 최대공약수) |
| `--gamma` | R1 정규화 가중치. 학습 초반 D가 발산하면 2배로 올립니다 | `0.0002 × H × W / batch` |
| `--freezed` | 고정할 D 앞쪽 레이어 수 (Freeze-D) | 0 |
| `--snap` | 스냅샷 간격 (ticks, 1 tick = 4 kimg) | 25 |
| `--metrics` | 메트릭 목록 또는 `none`. `physval`은 val에서 ΔEv 등을 잽니다 | physval |
| `--seed` | 랜덤 시드 | 0 |
| `--resume` | Stage 2 스냅샷에서 재개 | - |
| `--workers` | DataLoader 워커 수 | 4 |
| `--nobench` | cuDNN 벤치마킹 비활성화 | False |
| `--allow-tf32/--no-allow-tf32` | convolution과 행렬곱을 TF32로 계산. 값은 FP32로 저장합니다 | True |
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
| `--input` | cd/m²로 보정된 NFoV HDR (.exr, .hdr). 없으면 랜덤 생성(상대값) | - |
| `--output` | 출력 HDR | output_fisheye.hdr |
| `--focal_mm` | 초점거리 (mm, 풀프레임 환산). 수직 화각은 사진 비율에 맞춰 계산합니다. 없으면 대화형 입력 | - |
| `--vfov` | 수직 화각 (°). `--focal_mm`보다 우선합니다. 찍은 뒤 잘라낸 사진이면 직접 넣습니다 | - |
| `--az`, `--el`, `--roll` | 카메라 방향 (°, +오른쪽, +위, +시계) | 0 |
| `--inv_steps` | Inversion 스텝 | 450 |
| `--w_radius` | w와 W 평균의 거리 상한 (`w_std` 단위). 큰 값이면 제약 없음 | 1.0 |
| `--tune` | 입력에 맞춘 튜닝 (`none`, `pti`, `adapter`, `all`). `pti`는 StyleLight의 원래 방식입니다. 어댑터가 없으면 `adapter`는 `none`이 됩니다 | none |
| `--tune_steps` | 튜닝 스텝. `pti`는 LPIPS가 0.06 이하면 먼저 멈춥니다 | `pti` 350, 나머지 100 |
| `--composite/--no-composite` | 입력 영역을 사진의 실측값으로 덮어쓰기 | True |
| `--tta` | Test-Time Adaptation (새 도메인 전용). Stage 2 스냅샷이 필요하고, 켜면 `--tune`은 무시됩니다 | False |
| `--sr` | 초해상도 방식 (`swinir`, `bicubic`, `none`) | swinir |
| `--sr_model` | SwinIR 가중치 (`--sr swinir`일 때 필수) | - |
| `--save_intermediate` | 파노라마, 크롭, 업스케일을 EXR로 저장 (VIEW 없음) | False |
| `--truncation` | 랜덤 생성의 truncation psi | 0.7 |
| `--seed` | 랜덤 시드. 지정하면 같은 장비와 버전에서 결과를 재현합니다 | - |
| `--device` | 연산 장치 | cuda |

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
| `--outdir` | 출력 디렉토리. 같은 경로로 다시 실행하면 이어서 계산합니다. `--limit` 외의 설정이나 체크포인트가 다르면 실행을 거부하므로 새 경로를 씁니다 | **필수** |
| `--checkpoint` | 스냅샷 (평가할 때 필수) | - |
| `--data` | Laval 512×1024 디렉토리 (평가할 때 필수) | - |
| `--split` | 분할 JSON (평가할 때 필수) | - |
| `--subset` | 평가 분할. 설정을 비교할 때는 `val`을 씁니다 | test |
| `--vfov` | 수직 화각 (°). 입력은 4:3으로 자릅니다 | 58.9 |
| `--views` | 이미지당 시선 방향 수 | 4 |
| `--seed` | 랜덤 시드. 이미지와 방향마다 난수를 고정해 체크포인트를 같은 조건에서 비교합니다. 같은 장비와 버전에서는 결과도 같습니다 | 0 |
| `--sr`, `--sr_model` | 초해상도 방식과 SwinIR 가중치 (`--sr swinir`일 때 필수) | swinir, - |
| `--inv_steps`, `--w_radius`, `--tune`, `--tune_steps`, `--tta` | 추론과 같음. 덮어쓰기 전후의 지표는 항상 함께 냅니다 | 추론과 같음 |
| `--limit` | 이미지 수 제한 | 전체 |
| `--dgp_csv` | `name,dgp_pred,dgp_gt[,dgp_pred_model]` CSV. 지정하면 DGP 차이와 등급 정확도만 집계 | - |

---

## 8. 설정 확인과 테스트

```bash
# 학습 옵션만 출력
python train_stage1.py --data stage1_root --outdir runs --batch 16 --batch-gpu 4 -n

# 테스트 (소형 네트워크. GPU가 없으면 tests/test_gpu.py는 건너뜁니다)
python -B -m pytest tests -q

# GPU 확인만 (단계별 시간과 메모리 출력)
python -B -m pytest tests/test_gpu.py -q -s

# 실제 SwinIR 가중치 포함
SWINIR_WEIGHTS=<pth> python -B -m pytest tests/test_sr.py -q
```
