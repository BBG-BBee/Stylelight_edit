# Stage 1 데이터 준비

Stage 1은 합성 LDR 파노라마를 pseudo-HDR로 변환한 데이터를 주력으로 쓰고, 소량의 실사 HDR을 앵커로 섞습니다. 역톤매핑 모델 선정과 변환은 사용자가 직접 수행합니다. 저장소는 선별 목록, 입력 규격, 변환 결과 검증, 혼합 샘플링을 제공합니다.

---

## 1. 구성

| 소스 | 원본 | 사용량 | 형식 | 선별 방법 | 학습 비중 |
|------|------|--------|------|-----------|-----------|
| Structured3D | 21,800 | ~12,000 | PNG LDR → pseudo-HDR | 방 유형 균등 | 33% |
| Realsee3D (합성만) | 9,000 씬 | ~25,000 | JPG LDR → pseudo-HDR | depth 기반 FPS | 60% |
| Poly Haven + ambientCG | ~50 | ~1,200 (yaw 12 × flip 2) | 실사 HDR EXR | 수동 | 7% |

S2R-HDR은 쓰지 않습니다. ERP 파노라마가 아니어서 천정과 바닥 구조를 학습할 수 없기 때문입니다.

비중은 데이터를 복제하지 않고 가중 샘플링으로 맞춥니다. `--shares`로 바꿀 수 있고, 학습 시작 시 모의 추출 비중이 로그에 남습니다.

### 증강 원칙

| 증강 | 적용 | 이유 |
|------|------|------|
| elevation/roll 기울기 | 전 소스, `--tilt_prob 0.5` | 손으로 찍은 입력의 흔들림 대응. oversampling 용도가 아니며, 보간 없는 이미지를 남겨 하이라이트를 보존합니다 |
| 노출 스케일링 | 실사 HDR만, 확률 0.5, 0.5~2.0배 | pseudo-HDR은 이미 추정값이라 왜곡이 누적됩니다 |
| yaw 12 × flip 2 | 실사 HDR만 | 원본 ~50장을 ~1,200개 항목으로 늘립니다 |
| 색온도 | 사용 안 함 | DGP는 휘도 기반이라 의미가 없습니다 |
| ERP 스트레칭 | 사용 안 함 | 구면 기하를 깨뜨립니다 |
| 판별자 증강 (ADA) | 사용 안 함 | 색, 스케일, 회전을 포함해 위 원칙과 충돌합니다 |

---

## 2. 전체 순서

```bash
# 2.1 변환 대상 선별
python data_preprocessing/prepare_stage1.py select-realsee \
    --zip_glob '<Realsee3D>/synthetic_scene_pack.zip.*' \
    --out data_splits/selection/realsee.csv
python data_preprocessing/prepare_stage1.py select-structured3d \
    --root <Structured3D> --check
python data_preprocessing/prepare_stage1.py select-structured3d \
    --root <Structured3D> --out data_splits/selection/structured3d.csv

# 2.2 Realsee3D JPG 추출 (Structured3D는 선별 CSV의 경로를 그대로 사용)
python data_preprocessing/prepare_stage1.py extract-realsee \
    --selection data_splits/selection/realsee.csv \
    --zip_glob '<Realsee3D>/synthetic_scene_pack.zip.*' \
    --out ldr/realsee

# 2.3 사용자가 pseudo-HDR로 변환해 raw/ 아래에 저장 (3장 규격)

# 2.4 소스별 100장으로 게이트 확인
python data_preprocessing/prepare_stage1.py ingest \
    --raw_root raw --selection_dir data_splits/selection \
    --laval_root <Laval> --laval_split data_splits/laval_split.json \
    --out_root stage1_pilot --pilot 100 --ldr_root ldr

# 2.5 게이트 통과를 확인한 뒤 전량 처리
python data_preprocessing/prepare_stage1.py ingest \
    --raw_root raw --selection_dir data_splits/selection \
    --laval_root <Laval> --laval_split data_splits/laval_split.json \
    --out_root stage1_root --ldr_root ldr
```

### Realsee3D 선별

- **기술자:** 깊이를 m로 바꿔 `log(d+0.1)`을 64×32로 줄이고 `sqrt(cos(lat))`로 가중합니다.
- **FPS:** 씬마다 FPS로 후보를 최대 6개 고른 뒤, 전체를 선택 당시 최소 거리의 내림차순으로 모아 25,000개를 고릅니다.
- **효과:** 150씬 파일럿에서 내부 최소 거리가 임의 선택 0.670에서 0.925로 늘었습니다.
- **실행:** 분할 ZIP을 해제하지 않고 직접 읽습니다. 씬마다 `<out>.partial.jsonl`에 기록하므로 중단되면 같은 명령으로 이어집니다.
- **결과:** 선별을 마친 `data_splits/selection/realsee.csv`가 저장소에 있으므로 다시 돌릴 필요가 없습니다. 25,000개, 9,000개 씬 전부 포함, 씬당 1~6개, 선택 당시 최소 거리의 최솟값 0.872입니다.

### Structured3D 선별

`full` 구성의 `rawlight` 조명만 씁니다. `annotation_3d.json`의 방 유형별로 물채우기 방식으로 고르고, 유형 안에서는 씬을 번갈아 고릅니다. door, window, outwall은 제외합니다. 첫 10씬의 매핑률이 95% 미만이면 중단합니다. 실제 데이터로 시험하지 못했으므로 데이터를 받은 뒤 `--check`로 먼저 확인하세요.

---

## 3. 변환 결과 입력 규격

```
raw/
├── structured3d/<scene>__<room>.exr
├── realsee/<scene>__<vp>.exr
├── real/<임의이름>.exr
└── conversion.json
```

| 항목 | 규격 |
|------|------|
| 픽셀 | 선형 RGB. 감마 인코딩 금지 |
| 비율과 크기 | 2:1, 높이 512 이상 |
| 값 | 모델 원출력. 임의 게인을 곱하지 않습니다 |
| 파일 이름 | 선별 CSV의 `stem`과 일치 |

`conversion.json`에는 소스별로 모델, 커밋, 가중치 sha256, 입력 해상도, 입력 인코딩을 적습니다. 없으면 게이트가 걸립니다.

```json
{
  "realsee": {"model": "...", "commit": "...", "weights_sha256": "...", "input_size": "...", "input_encoding": "sRGB"},
  "structured3d": {"model": "...", "commit": "...", "weights_sha256": "...", "input_size": "...", "input_encoding": "sRGB"}
}
```

---

## 4. ingest 검증

### 파일 거부

아래에 해당하는 파일은 건너뛰고 `stats.json`의 `rejected`에 사유를 남깁니다.

- 읽기 실패 또는 RGB 채널 없음
- 2:1이 아니거나 높이가 512 미만
- NaN 또는 Inf 포함
- 음수 픽셀 0.1% 초과 (이하면 0으로 자름)
- 전부 검정

높이가 512보다 크면 `log_domain_resize`로 줄입니다.

### 소스 게이트

하나라도 걸리면 `manifest.csv`를 만들지 않습니다. 내용을 보고 원인을 해결하거나, 감수하기로 결정했을 때만 `--force`로 통과합니다.

| 게이트 | 대상 | 조건 | 의미 |
|--------|------|------|------|
| 이음새 | 전체 | 불연속 이미지 > 5% | 좌우 끝이 이어지지 않음 |
| 바닥 결손 | 전체 | 결손 이미지 > 5% | 값 0 영역이 있음 |
| 변환 정보 | pseudo-HDR | `conversion.json`에 없음 | 재현 불가 |
| 하이라이트 | pseudo-HDR | `frac≥300` 또는 `frac≥1000`의 중앙값이 Laval의 10% 미만 | 역톤매핑이 고휘도를 만들지 못함 |
| 감마 | pseudo-HDR (`--ldr_root` 지정 시) | 중간조 log-log 기울기가 1에서 0.15 초과로 벗어남 | 0.45 근처면 감마 인코딩 의심 |
| 선별 일치 | pseudo-HDR | 선별에 없는 파일, 또는 전량 처리에서 빠진 파일 | 입력 오류 |

Laval train 기준값은 `frac≥300` 0.00719, `frac≥1000` 0.00326입니다.

!!! warning "하이라이트 게이트"
    역톤매핑 선택이 Stage 1의 고휘도 표현을 크게 좌우합니다. 단순 sRGB 역변환은 파일럿에서 `frac≥300`이 0으로 나와 이 게이트에 걸렸습니다. 게이트가 걸리면 모델을 바꿀지 실사 비중을 조정할지 그때 결정해야 합니다.

### 스케일 앵커

앵커 A는 Laval train의 이미지별 휘도 중앙값의 중앙값입니다 (A = 11.99 cd/m²).

| 소스 | 게인 | 이유 |
|------|------|------|
| pseudo-HDR | 소스당 상수 `A / median_i(m_i)` | 이미지 간 상대 노출을 보존합니다 |
| 실사 HDR | 이미지별 `A / m_i` | 원본의 절대 스케일을 알 수 없습니다 |

게인은 소스 간 스케일만 맞춥니다. 절대 휘도는 Stage 2와 추론의 노출 정렬에서 다룹니다.

---

## 5. 산출물

```
stage1_root/
├── manifest.csv              # relpath, source, gain, median, p99, p999, max, frac300, frac1000
├── stats.json                # 소스별 요약, 게이트, 거부 목록, 변환 정보
├── contact_<source>.png      # 소스별 샘플 확인용
├── laval_reference.json      # 앵커와 Laval 기준값
├── structured3d/ realsee/ real/
```

512×1024 EXR(FLOAT, PIZ)은 장당 약 5MB이므로 전량이면 약 190GB입니다. 학습 중 EXR을 그대로 읽으니 클라우드에서는 로컬 SSD에 두세요.

학습은 이 디렉토리를 `--data`로 받습니다.

```bash
python train_stage1.py --data stage1_root --outdir training-runs-stage1 --batch 16 --batch-gpu 8
```

---

## 6. 한계

- **실사 앵커 반복:** 50장을 7%로 뽑으면 원본당 노출이 Realsee3D의 약 58배입니다. D가 암기할 위험이 있으니 Stage 1 샘플과 실사 이미지의 최근접 점검을 함께 하세요.
- **pseudo-HDR 형식:** Realsee3D는 실제 ZIP으로 선별과 추출을 시험했습니다. Structured3D와 Poly Haven은 합성 트리로만 시험했습니다.
- **Laval 단위:** hdrdb.com에 접속되지 않아 공식 문서로 단위를 확인하지 못했습니다. 값 분포는 cd/m²로 보입니다.
