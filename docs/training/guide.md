# HDR 파노라마 생성 모델 학습 가이드

## 1. 개요

학습은 두 단계입니다. Stage 1은 합성 데이터로 파노라마 구조를 학습하고, Stage 2는 Laval 실측 데이터로 휘도를 보정합니다. 추론은 NFoV HDR 사진 한 장에서 파노라마를 추정해 evalglare용 fisheye HDR로 저장합니다.

```
데이터 준비 → Stage 1 → Inversion 짝 계산 → Stage 2 → 추론 → 평가
```

명령어 옵션 전체는 [CLI 레퍼런스](cli-reference.md)를 참조하세요.

---

## 2. 환경

```bash
conda create -n stylelight_cu128 python=3.10
conda activate stylelight_cu128
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python setup_diagnoze.py
python -m pytest tests -q
```

RTX 5090(`sm_120`)에는 CUDA 12.8 빌드가 필요합니다. 기존 문서의 torch 2.1 + CUDA 12.1 빌드에는 이 아키텍처가 없습니다.

전체 FP32 연산을 사용하므로 FP16 대비 메모리 사용량이 큽니다. 스냅샷 하나가 약 370MB, `latest-state.pt`가 약 500MB입니다. Stage 1 기본 설정(`--kimg 10000 --snap 100`)이면 스냅샷만 약 10GB입니다. 스냅샷은 원격에 백업하세요.

### 클라우드 시작 전 확인

아래 항목은 로컬(RTX 4070)에서 확인할 수 없어 본 학습 전에 직접 확인해야 합니다.

- [ ] 드라이버 570 이상, `torch.cuda.get_arch_list()`에 `sm_120` 포함, `torch.cuda.get_device_capability()==(12,0)`
- [ ] `python -B -m pytest tests -q -s` 통과. `tests/test_gpu.py`가 아키텍처 지원, grid_sample 2차 미분, TorchScript VGG 로드, 512×1024 1스텝(R1, PL)을 GPU에서 확인하고 단계별 시간과 메모리를 출력합니다
- [ ] VGG16, Inception, AlexNet, SwinIR 가중치를 미리 캐시
- [ ] 데이터 sha256 대조
- [ ] `--batch-gpu` 4, 8, 12로 각각 2틱씩 처리량과 메모리 측정
- [ ] 강제 종료 후 `--resume` 동작 확인, 스냅샷 원격 백업 설정
- [ ] Stage 1 체크포인트가 나오면 Stage 2 본 학습 전에 손실 가중치 파일럿 실행 (6.5절)

---

## 3. 데이터

### 3.1 Laval (Stage 2, 평가)

`indoorDatasetCalibrated_downscale` 2,306장(512×1024 EXR)을 그대로 씁니다. 분할은 저장소의 `data_splits/laval_split.json`입니다.

| 분할 | 장수 | 용도 |
|------|------|------|
| train | 1,896 | Stage 2, 앵커 계산 |
| val | 100 | 스냅샷 선택 |
| test | 310 | 최종 평가 |
| test_selected | 284 | test의 부분집합. 기존 `test_selected.txt` |

촬영 묶음(파일 이름 prefix) 단위로 나눠 분할 간 누수를 막습니다.

```bash
python data_preprocessing/prepare_datasets.py --dataset validate --input_dir <Laval>
```

원본에서 다시 만들 때는 `--dataset laval`로 리사이즈합니다. EXR은 값 그대로, `.hdr`은 `×179/EXPOSURE`를 적용해 읽습니다.

**바닥 결손:** Laval의 바닥 쪽에는 값 0인 영역이 있습니다(픽셀 11.9%, 입체각 3.5%). L_phys, inversion, 평가에서 제외하고, D에는 같은 배치의 fake에도 같은 마스크를 적용합니다.

### 3.2 Stage 1

[Stage 1 데이터 준비](data-stage1.md)를 따릅니다. pseudo-HDR 변환 후 `ingest`가 만드는 디렉토리를 학습에 사용합니다.

---

## 4. Stage 1: 구조 학습

```bash
python train_stage1.py --data stage1_root --outdir training-runs-stage1 --batch 16 --batch-gpu 8
```

### 4.1 구성

| 항목 | 설정 |
|------|------|
| 손실 | GAN + R1 + Path Length. 랜덤 z에는 짝이 없으므로 LPIPS, L2는 쓰지 않습니다 |
| G 출력 | ToRGB는 전부 선형, 합산 후 `output_scale × softplus` 1회 (`--output_scale 10`) |
| D 입력 | `T(L) = log1p(L) / log1p(1e4) × 2 − 1`. real과 fake에 동일 적용하고 R1, PL도 이 도메인에서 계산 |
| 정밀도 | Full FP32 (`num_fp16_res=0`, `conv_clamp=None`) |
| R1 gamma | `0.0002 × H × W / batch` |
| 기본 길이 | 10,000 kimg |

### 4.2 모니터링

`log.txt`에 틱마다 fake 휘도 분포(`median`, `p99`, `p99.9`, `max`, `negative`)가 남습니다. `reals.png`, `fakes*.png`는 이미지별 노출 정규화 톤매핑으로 저장되므로 절대 밝기 비교에는 쓸 수 없습니다.

fake 휘도 중앙값이 앵커(약 12 cd/m²) 근처에 오는지, `negative`가 0인지 확인하세요.

비유한 gradient가 생긴 스텝은 건너뛰고 개수를 기록합니다. 한 틱에 10회를 넘으면 학습을 중단합니다.

### 4.3 재개

```bash
python train_stage1.py --data stage1_root --outdir training-runs-stage1 --batch 16 --batch-gpu 8 \
    --resume training-runs-stage1/<run>/network-snapshot-005000.pkl
```

`cur_nimg`, `cur_tick`, `pl_mean`을 복원하고, 같은 디렉토리의 `latest-state.pt`에서 옵티마이저 상태를 읽습니다.

### 4.4 체크포인트 선택

`--metrics fid10k_full`로 FID를 켤 수 있습니다(기본은 끔). FID는 톤매핑한 이미지로 계산하므로 구조 품질만 봅니다. 샘플 품질과 함께 판단하세요.

---

## 5. Inversion 짝 계산

L_phys는 예측과 정답의 짝이 필요합니다. 랜덤 z에는 짝이 없으므로, Laval 이미지마다 Stage 1 G에서 `(w, log_s)`를 미리 구합니다.

```bash
# 파일럿: yaw와 재시작의 효과 확인
python precompute_inversion.py --stage1_ckpt stage1.pkl --data <Laval> \
    --split data_splits/laval_split.json --outdir pairs_pilot --limit 64 --yaw_search 4 --restarts 2

# 전량 (train, val)
python precompute_inversion.py --stage1_ckpt stage1.pkl --data <Laval> \
    --split data_splits/laval_split.json --outdir pairs
```

결과는 `pairs.npz`(`names, w, log_s, phys, struct, yaw_px`)와 `pairs_meta.json`입니다. 중단되면 같은 명령으로 이어집니다.

Stage 2는 `pairs_meta.json`의 `stage1_sha1`이 체크포인트와 다르면 시작을 거부합니다.

### 소요 시간과 배치

RTX 4070 Laptop(8GB)에서 512×1024로 잰 값입니다.

| `--batch` | 스텝당 | 장당 | 할당 / 예약 메모리 |
|-----------|--------|------|--------------------|
| 1 | 0.148초 | 0.148초 | 2.32 / 2.95GB |
| 2 | 0.307초 | 0.153초 | 3.96 / 5.23GB |
| 3 | 0.469초 | 0.156초 | 5.61 / 7.49GB |
| 4 | 6.095초 | 1.524초 | 7.24 / 9.23GB |

- 배치를 늘려도 장당 시간은 줄지 않았습니다. 이 속도면 300스텝 기준 장당 45초, train과 val 1,996장에 약 25시간입니다. 5090의 시간은 `--limit 64` 파일럿으로 재서 계획하세요.
- 메모리는 장당 약 1.65GB씩 늘어납니다. 예약 메모리가 VRAM을 넘기면 WSL에서는 오류 없이 장당 약 10배 느려졌습니다. 스텝 시간이 갑자기 늘면 `--batch`를 낮추세요.

### 노출 정렬

생성 파노라마에 이미지별 배율 s를 곱해 입력의 측정값에 맞춥니다.

$$\log s = \frac{\sum_{mask} \sin\theta \, [\log(Y_{target}+\epsilon) - \log(Y_{pred}+\epsilon)]}{\sum_{mask} \sin\theta}$$

최종 휘도는 `s × G(w)`입니다. L_phys와 DTAM은 s를 곱한 뒤의 cd/m² 기준으로 계산합니다. `--no-exposure_align`으로 끌 수 있지만, 그러면 G가 절대 스케일까지 맞춰야 합니다.

---

## 6. Stage 2: 물리 보정

```bash
python train_stage2.py --stage1_ckpt stage1.pkl --data <Laval> --pairs pairs/pairs.npz \
    --split data_splits/laval_split.json --outdir training-runs-stage2 --batch 8 --batch-gpu 4
```

### 6.1 손실

`Gboth` 단계에서 손실을 각각 역전파합니다.

| 손실 | 입력 | 기본 가중치 |
|------|------|-------------|
| L_phys | 사전 계산한 `G(w_i)·s_i` vs `정답_i` | 1.0 |
| L_consist | 같은 랜덤 w의 Stage 1 G vs 현재 G. 이미지별 노출 정규화 톤매핑 후 LPIPS | 0.5 |
| L_GAN | 랜덤 z의 적대적 손실. D에는 fake에 s와 결손 마스크를 적용 | 1.0 |

$$L_{phys} = \frac{\sum_{valid} \sin\theta \cdot W_{DTAM}(Y_{gt}) \cdot |PU21(s Y_{pred}) - PU21(Y_{gt})|}{\sum_{valid} \sin\theta}$$

PU21은 공식 `banding_glare` 파라미터를 쓰고, 손실에서는 1e4 cd/m² 위를 로그로 외삽합니다(Laval의 53%가 최대값 1e4 초과).

### 6.2 S2R-Adapter

G의 affine 레이어에 2-브랜치 어댑터를 넣고 어댑터만 학습합니다. 512×1024에서 어댑터는 260만 개로 전체의 7.9%입니다. 체크포인트는 병합하지 않은 상태로 저장합니다. 상세는 [S2R-Adapter](../technical/s2r-adapter.md)를 참조하세요.

### 6.3 증강

틸트는 D에 들어가는 실제 이미지에만 적용합니다(`--tilt_prob 0.5`). L_phys 짝에는 적용하지 않습니다. inversion을 원본 이미지로 계산했기 때문입니다.

### 6.4 길이와 스냅샷 선택

기본 1,000 kimg입니다(train 1,896장 기준 약 527 epoch). 스냅샷마다 `physval` 메트릭이 val에서 `G_ema(w_val)·s`로 4방향 ΔEv, RMSE_trans, p99.9 비를 계산합니다. 이 값은 정답으로 구한 w를 쓰므로 어댑터 보정 품질을 보는 지표입니다. 실제 NFoV 입력 성능은 7장의 평가로 확인합니다.

### 6.5 손실 가중치 파일럿 (본 학습 전 필수)

기본 가중치는 초기 설계값이며, 학습된 G로 측정한 적이 없습니다. 스모크(128×256, 2 kimg G, train 12장, 어댑터 300스텝)에서는 첫 스텝의 어댑터 gradient 크기가 L_GAN 5.31, L_phys 0.126으로 약 42배 차이 났고, 기본값에서는 L_phys가 오히려 늘었습니다.

| 설정 | train L_phys (시작 0.2054) | val L_phys (시작 0.1270) |
|------|---------------------------|-------------------------|
| L_phys만 | 0.1601 | 0.1217 |
| λ_gan 0.01 | 0.1701 | 0.1185 |
| λ_gan 0.1 | 0.1826 | 0.1207 |
| λ_gan 1.0 (기본) | **0.2266** | **0.1473** |

값은 50~300스텝의 6개 측정 평균이고, L_phys만 쓴 행을 빼면 λ_consist는 0.5입니다. G가 덜 학습됐고 D가 12장을 암기하는 극단적 조건이라 이 수치를 본 학습에 그대로 옮길 수 없습니다. 그래서 기본값은 바꾸지 않았습니다.

어댑터 학습률을 1e-3에서 2e-4로 낮춰도 경향은 같았습니다(λ_gan 1.0은 train 0.2204, val 0.1437, λ_gan 0.1은 train 0.1839, val 0.1252). 학습률보다 λ_gan의 영향이 크므로 파일럿에서는 λ_gan만 비교합니다.

실제 Stage 1 체크포인트로 두 값을 짧게 비교한 뒤 본 학습 값을 정하세요.

```bash
for gan in 1.0 0.1; do
    python train_stage2.py --stage1_ckpt stage1.pkl --data <Laval> --pairs pairs/pairs.npz \
        --split data_splits/laval_split.json --outdir pilot-gan$gan --batch 8 --batch-gpu 4 \
        --lambda_gan $gan --kimg 60 --snap 5
done
```

- 틱마다 `Stage 2 loss: phys ... consist ... gan ...`이 출력됩니다. `phys`가 줄지 않는 설정은 버립니다.
- 남은 설정 중 `metric-physval.jsonl`의 `physval_delta_ev`가 낮은 쪽을 고릅니다. L_phys는 PU21로 고휘도를 압축하므로, 스모크에서 L_phys가 줄어도 ΔEv는 함께 줄지 않았습니다(L_phys만: val ΔEv 중앙값 28.9% → 47.5%). 스냅샷도 ΔEv로 고르세요.

---

## 7. 추론과 평가

### 7.1 추론

```bash
python inference/validation_pipeline.py --checkpoint stage2.pkl \
    --input nfov.exr --focal_mm 23 \
    --sr swinir --sr_model 001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth \
    --output fisheye.hdr
```

| 단계 | 내용 |
|------|------|
| 1 | NFoV를 inverse mapping으로 ERP에 배치 (`--az`, `--el`, `--roll`은 도) |
| 2 | Inversion으로 w와 s 추정 (`--inv_steps 450`). w는 W 평균에서 `--w_radius`×`w_std` 이내에서만 찾습니다 |
| 3 | 입력 맞춤 튜닝 (선택, `--tune adapter`). G 복사본에만 적용하고, 입력 밖은 튜닝 전 출력에 묶습니다 |
| 4 | `G(w)·s` 생성 후 입력 영역을 실측값으로 합성 |
| 5 | 시선 방위 기준 전방 180° 크롭 |
| 6 | 초해상도. SwinIR는 `log1p` 정규화 후 에너지 역투영 |
| 7 | Angular fisheye 변환. 원 밖은 0 |
| 8 | Radiance HDR 저장. `VIEW= -vta -vv 180 -vh 180`, `rgb·(Y709/Y_rad)/179` |

SwinIR 가중치를 지정하지 않으면 오류가 납니다. 대체하지 않으려면 `--sr bicubic` 또는 `--sr none`을 명시하세요.

**SwinIR와 bicubic 비교.** SwinIR는 LDR로 학습된 모델입니다. Laval val 32장의 전방 크롭을 절반으로 줄였다가 복원한 결과는 저해상도를 만든 방식에 따라 갈렸습니다.

| 저해상도 생성 | 업스케일 | PU21-PSNR | 톤매핑 LPIPS | 1,000 cd/m² 이상 에너지 |
|---------------|----------|-----------|--------------|-------------------------|
| 로그 리사이즈 | SwinIR | 38.73 | 0.0309 | 0.865 |
| 로그 리사이즈 | bicubic | 40.01 | 0.0473 | 0.916 |
| 로그 도메인 bicubic | SwinIR | 43.97 | 0.0178 | 0.925 |
| 로그 도메인 bicubic | bicubic | 40.86 | 0.0587 | 0.918 |

SwinIR의 학습 열화에 가까운 아래 두 행에서는 32장 모두 SwinIR가 앞섰습니다. 로그 리사이즈 입력에서는 PU21-PSNR이 32장 중 30장에서 낮았지만 LPIPS는 31장에서 앞섰습니다. 실제 입력인 G 출력은 어느 쪽도 아니므로, 실제 G에서 `--sr swinir`와 `--sr bicubic`으로 DGP 결과를 비교해 정하세요. 어느 쪽이든 에너지 역투영으로 블록 평균 휘도를 입력과 맞추므로 Ev에는 거의 영향이 없습니다.

**w 제약.** 소형 G(2 kimg, 128×256)와 Laval test 8장을 시드 4개로 측정했습니다(450스텝, NFoV 55.1°, 튜닝 없음).

| `--w_radius` | ΔEv 절댓값 중앙값의 시드별 범위 | 시드 평균 |
|--------------|--------------------------------|-----------|
| 제약 없음 | 42.6~45.6% | 43.6% |
| 1.15 | 31.2~43.7% | 39.9% |
| 1.0 (기본) | 26.0~33.6% | 28.9% |
| 0.85 | 27.0~30.8% | 28.7% |

입력 밖이 무너진 경우는 이 측정에서 모두 32회 중 0회였고, 제약 없이 돌린 앞선 시드 없는 실행에서 8장 중 1장 나왔습니다. G가 직접 만든 이미지를 입력하면 제약과 상관없이 ΔEv가 2.0~2.4%로 복원되므로, 제약은 G의 표현 범위를 넘는 입력에만 작용합니다. 적정 반경은 G에 따라 달라질 수 있으니 실제 G에서 7.2의 평가를 `--w_radius`를 바꿔 비교하세요. 제약을 없애려면 큰 값을 줍니다.

**튜닝 기본값.** 같은 G와 8장을 시드 하나로 측정했습니다(`--w_radius 1.0`, 어댑터 100스텝).

| 설정 | ΔEv 절댓값 중앙값 | 입력 밖이 무너진 이미지 |
|------|-------------------|-------------------------|
| 튜닝 없음 (기본) | 26.4% | 0/8 |
| 입력만 보고 튜닝 | 40.3% | 2/8 |
| 입력 밖을 묶고 튜닝 | 25.8% | 0/8 |

입력 영역은 최종 출력에서 실측값으로 덮이고, 입력 밖을 묶은 튜닝은 ΔEv를 줄이지 못했습니다(차이가 7.2절의 시드 변동 안에 있습니다). 그래서 기본값은 `--tune none`입니다. 실제 G에서는 7.2의 평가를 `--tune none`과 `--tune adapter`로 각각 돌려 비교하세요.

evalglare는 사용자가 실행합니다.

```bash
evalglare -vta -vv 180 -vh 180 fisheye.hdr
```

### 7.2 평가

```bash
python evaluate_physical.py --checkpoint stage2.pkl --data <Laval> \
    --split data_splits/laval_split.json --subset test --outdir eval \
    --vfov 55.1 --views 4 --sr swinir --sr_model <pth>
```

Laval test에서 NFoV 입력을 시뮬레이션하고, s를 입력만으로 구해 정답과 비교합니다. 정답의 바닥 결손은 예측에도 같이 적용합니다.

| 출력 | 내용 |
|------|------|
| `metrics.csv` | 이미지×방향별 ΔEv, RMSE_trans, PU21-PSNR 등. 다시 실행하면 이어서 계산 |
| `summary.json` | test와 test_selected 요약, 한계 |
| `pred/*.hdr`, `gt/*.hdr` | evalglare 입력 |
| `run_evalglare.sh` | evalglare 실행 예시 |

evalglare 결과를 `name,dgp_pred,dgp_gt` CSV로 모아 DGP 등급 정확도를 집계합니다.

```bash
python evaluate_physical.py --outdir eval --dgp_csv eval/dgp.csv
```

310장×4방향은 inversion 1,240회로, 4070 기준 약 24시간입니다. 시간이 부족하면 `--limit`, `--views`로 줄이세요. `--inv_steps`를 줄이면 결과 자체가 달라집니다(7.3절 표의 200스텝과 450스텝).

평가는 `cudnn.deterministic`을 켜므로, 같은 장비와 버전에서 같은 명령을 다시 실행하면 결과가 바이트까지 같습니다. 시드를 바꾸면 결과가 달라집니다. 소형 G와 Laval test 8장에서 시드 4개의 ΔEv 절댓값 중앙값은 26.0~33.6%였고, 시드 간 범위의 이미지별 중앙값은 ΔEv 3.9%(최대 22.7%), log s 0.196(최대 0.754)이었습니다. 8장 규모의 차이는 설정 비교의 근거가 되지 못하니 이미지를 충분히 늘려 비교하세요.

### 7.3 TTA (선택)

`--tta`로 켭니다. 기본은 끔이며, 학습에 쓰지 않은 새 도메인을 추론할 때만 사용합니다. 증강별로 inversion을 반복하므로 시간이 증강 수만큼 늘어납니다(4070, 512×1024, 450스텝 기준 장당 약 6분).

1. Identity, 좌우 반전, 화이트밸런스 2종, 채널 순열로 각각 inversion
2. 입력 밖 영역의 log 도메인 분산으로 불확실성 U 계산 (0~0.5)
3. 스케일을 `학습값 × (1 ∓ U)`로 조절
4. 임시 정답 `m·입력 + (1−m)·G_teacher(w)·s`에 맞춰 어댑터만 튜닝

노출 증강은 노출 정렬이 상쇄하므로 기본에서 뺐습니다. 조절과 튜닝은 이미지마다 G 복사본에만 적용합니다.

소형 G와 Laval test 8장으로 측정한 결과입니다.

| 설정 | ΔEv 절댓값 중앙값 | 입력 밖이 무너진 이미지 |
|------|-------------------|-------------------------|
| inversion 200스텝 | 41.6% | 0/8 |
| inversion 200스텝 + TTA | 41.4% | 0/8 |
| inversion 450스텝 (기본) | 25.3% | 0/8 |

TTA는 붕괴 없이 동작했지만 효과는 없었습니다. U가 0.005로 작아 스케일이 거의 움직이지 않았습니다. 새 도메인이나 실제 G에서 효과가 있는지는 확인하지 못했습니다.

---

## 8. 한계

수치는 Laval 측정값입니다. 평가 결과를 해석할 때 함께 보세요.

### 8.1 절대 휘도

입력 영역은 실측값을 따르지만, 입력 밖은 모델 예측이라 절대 휘도를 **보장할 수 없습니다**.

| 항목 | 값 |
|------|-----|
| NFoV(55.1°, 4:3)가 담는 Ev 비율 | 중앙값 25% (p10 10.8%, p90 49.3%) |
| 목표 ΔEv < 10%에 필요한 입력 밖 Ev 정확도 | 약 13% 이내 |
| 입력을 쓰지 않은 기준 오차 (ΔEv 절댓값) | 중앙값 70.8% |
| s만 쓴 기준 오차 | 중앙값 38.9% |
| 입력 + s 기준 오차 | 중앙값 34.5% |

기준 오차는 구조 정보 없이 입력 Ev와 노출만으로 추정한 값입니다. 모델의 가치는 이 값을 얼마나 줄이는지로 판단하세요.

입력 HDR이 cd/m²로 보정돼 있지 않으면 출력 전체가 그만큼 틀어집니다.

s는 입력 영역의 로그 평균으로 구하므로 대부분의 픽셀을 차지하는 중간 휘도에 맞춰집니다. G가 고휘도를 충분히 만들지 못하면 그만큼 Ev가 낮게 나옵니다. 소형 G(fake p99.9 약 37 cd/m², 실제 약 4,500 cd/m²)에서는 ΔEv 부호값 중앙값이 약 −27%였습니다(8장, 시드 4개). 평가 때 ΔEv 절댓값과 함께 `delta_ev_signed`를 보세요.

### 8.2 로그 도메인 축소 편향

기존 Laval과의 일관성을 위해 로그 도메인 리사이즈로 통일했습니다. 로그 평균은 기하평균이라 선형 면적 평균보다 항상 작습니다. "피크 보존"이라는 이전 설명은 맞지 않습니다.

전체 해상도 원본이 있는 이상치 56장, 224뷰를 측정한 결과입니다(선형 면적 평균 대비).

| 지표 | Lanczos | 로그 | 선형 |
|------|---------|------|------|
| ΔEv 중앙값 | −0.02% | −6.34% | 0 |
| ΔEv p10~p90 | −1.14~+1.26% | −16.59~−2.38% | 0 |
| 피크 유지율 | 0.694 | 0.446 | 0.509 |
| 눈부심 구간 에너지 | 0.995 | 0.697 | 0.957 |
| 전이 구간 에너지 | 0.997 | 0.915 | 1.035 |
| ΣL²ω | 0.993 | 0.717 | 0.862 |
| PU21 오차 | 1.119 | 0.437 | 0.145 |

Lanczos는 음수 픽셀이 4.14% 생깁니다. EDGE 묶음에서 잡음 영향을 줄여도(사전 평균) ΔEv는 −4.46%, 눈부심 구간 유지율은 약 0.76이었습니다.

같은 정답으로 평가하면 이 편향은 ΔEv에 드러나지 않습니다. 정상 이미지의 값은 원본이 없어 확인하지 못했고, 없애려면 원본을 다시 전처리해야 합니다.

### 8.3 미확인 항목

- 5090 실행과 처리량, 다중 GPU 경로
- 실제 Stage 1 G의 inversion 품질과 어댑터 보정 효과
- 실제 G에서의 손실 가중치 (6.5절), 적정 `--w_radius`, 튜닝과 TTA의 효과
- 실제 G 출력에서 SwinIR와 bicubic의 우열 (7.1절)
- evalglare 실행 (로컬 미설치. 헤더와 값만 시험)
- Structured3D, Poly Haven 실데이터 형식, Laval 단위의 공식 확인

---

## 9. 문제 해결

| 증상 | 조치 |
|------|------|
| CUDA 메모리 부족 | `--batch-gpu`를 줄입니다. `--batch`는 유지되고 gradient accumulation이 늘어납니다 |
| 오류 없이 스텝이 갑자기 크게 느려짐 | VRAM 초과일 수 있습니다(WSL에서 장당 약 10배 감속 확인). 학습은 `--batch-gpu`, inversion은 `--batch`를 낮춥니다 |
| `no kernel image is available` | torch 2.7.1+cu128인지 확인합니다 |
| 학습 초반 판별자 발산 | `--gamma`를 2배로 올립니다 |
| Stage 2에서 구조 변형 | `--lambda_consist`를 1.0~2.0으로 올립니다 |
| Stage 2 `Loss/G/phys`가 줄지 않음 | `--lambda_gan`을 낮춥니다 (6.5절) |
| Stage 2 시작 거부 (`stage1_sha1`) | 같은 체크포인트로 `precompute_inversion.py`를 다시 실행합니다 |
| WSL에서 `/mnt` 읽기 ENOMEM | WSL 메모리 부족입니다. 데이터 도구는 재시도하지만, 메모리를 비우면 더 빠릅니다 |
| evalglare가 fisheye로 인식하지 못함 | `.hdr` 헤더에 `VIEW= -vta -vv 180 -vh 180`이 있는지 확인합니다 |
