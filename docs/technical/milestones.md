# 프로젝트 마일스톤

> 물리적 정합성 기반 HDR 뷰 확장 및 DGP 시뮬레이션

---

## 1. 프로젝트 정의 및 목표

본 프로젝트는 제한된 시야(NFoV)를 가진 단일 HDR 이미지를 입력받아, **360° HDR 파노라마**를 추정하고 전방 **180° 반구를 원형어안 HDR**로 출력하는 것을 목표로 한다.

### 1.1 핵심 목표

단순한 시각적 확장(Outpainting)을 넘어, **주광 눈부심 확률(DGP)** 계산에 필요한 **수직 조도($E_v$) 정합성**을 높인다. 입력 밖의 $E_v$는 모델 예측이므로 절대 휘도를 보장할 수는 없다. 측정된 한계는 [통합 보고서](integrated-report.md)에 있다.

### 1.2 해결 과제

휘도 전 구간을 물리량으로 다루고, **전이 구간**(300 ~ 1,000 $cd/m^2$)과 눈부심 구간에 높은 학습 가중치를 준다.

---

## 2. 핵심 R&D 전략

### 2.1 모델 아키텍처: HDR-Native StyleGAN2

| 항목 | 내용 |
|------|------|
| **기반 모델** | StyleLight (GAN) 기반 - LDM의 VAE 정보 손실(Blurring)을 피하기 위해 선택 |
| **출력 헤드** | ToRGB는 전부 선형, 합산 후 **`output_scale × softplus`** 1회 |
| **판별자 입력** | `T(L)=log1p(L)/log1p(1e4)*2-1` 도메인 |
| **해상도** | $512 \times 1024$ (Equirectangular) Native 출력 |

### 2.2 학습 전략: 2-Stage & S2R-Adapter

| 단계 | 데이터 | 목표 | DTAM |
|------|--------|------|------|
| **Stage 1** | 합성 pseudo-HDR + 실사 HDR | 파노라마 구조 학습 | OFF |
| **Stage 2** | Laval Photometric (실측) | 물리적 도메인 적응 | ON |

**S2R-Adapter 구조:**

- 2-브랜치 도메인 적응 구조 (공유 브랜치 + 전송 브랜치)
- 전송 브랜치: Transfer1(r1=1) + Transfer2(r2=128)

### 2.3 핵심 기술: S2R-Adapter, DTAM, 정밀도

| 기술 | 설명 |
|------|------|
| **S2R-Adapter** | 2-브랜치 도메인 적응 구조로 Stage 1 지식 보존하면서 물리 보정 (r1=1, r2=128) |
| **DTAM** | 휘도에 따라 가중치를 차등 부여. $T_{onset}=300$, $T_{peak}=1,000$ $cd/m^2$ |
| **노출 정렬** | 이미지별 배율 $s$로 입력의 측정값에 스케일을 맞춤. 최종 휘도는 $s \cdot G(w)$ |
| **정밀도** | 값은 float32로 저장하고 convolution과 행렬곱은 TF32로 계산. FP16은 쓰지 않음 |

---

## 3. 단계별 세부 마일스톤

### Milestone 1: 인프라 구축 및 데이터 파이프라인

**목표:** 물리적 정합성을 지원하는 하드웨어 및 소프트웨어 환경 구축

**세부 활동:**

1. **환경**
    - torch 2.7.1 + CUDA 12.8 (`sm_120`), Python 3.10. 본 학습은 클라우드 RTX 5090, 동작 확인은 로컬 RTX 4070
    - 고정 버전 `requirements.txt`, `tests/` 테스트

2. **데이터셋 준비**
    - Stage 1용: Structured3D 8,969장, Realsee3D 합성 16,238장 (pseudo-HDR), Poly Haven + ambientCG 120장 (실사 HDR, 학습 108 / 검증 12). [Stage 1 데이터](../training/data-stage1.md)
    - Stage 2용: Laval Photometric Indoor HDR 2,306장 (train 1,896 / val 100 / test 310)

3. **데이터 로더 개발**
    - 톤매핑/감마 보정 없이 선형 Float32 텐서 직접 로드
    - 로그 도메인 리사이즈로 기존 Laval과 통일 (이로 인한 편향은 [통합 보고서](integrated-report.md) 6.3절)

---

### Milestone 2: 모델 아키텍처 수정 및 초기화

**목표:** HDR 데이터를 손실 없이 처리할 수 있는 모델 구조 변경

**세부 활동:**

1. **출력층 교체**
    - 모든 ToRGB를 선형으로 두고 최종 합산 뒤에 `output_scale × softplus`를 적용

2. **FP16 제거**
    - `num_fp16_res=0`, `conv_clamp=None`
    - `torch.set_default_dtype(torch.float32)` 적용

3. **판별자 수정**
    - 하나의 D를 360° 파노라마 입력으로 사용. 전체 파노라마를 생성하므로 180° 전용 판별자는 두지 않음
    - real, fake 모두 같은 로그 도메인으로 변환

---

### Milestone 3: Stage 1 학습 (구조 학습)

**목표:** 파노라마의 공간 구조를 표현하는 W 공간 확보

**주요 전략:**

| 항목 | 설정 |
|------|------|
| **데이터** | Structured3D 46%, Realsee3D 46% (pseudo-HDR), 실사 HDR 8% 가중 샘플링 |
| **증강** | 임의 각도 yaw, 좌우 반전. 노출 증강은 실사 HDR에만 적용 |
| **마스킹** | DTAM 비활성화 (OFF) |
| **손실 함수** | GAN + R1 + Path Length. 랜덤 z에는 짝이 없어 LPIPS, L2 없음 |
| **가중치 평가** | 생성 표본의 고휘도 비율 ([학습 가이드](../training/guide.md) 4.5절) |
| **결과물** | Checkpoint-Stage1 |

---

### Milestone 4: Stage 2 학습 (물리적 정합성)

**목표:** Laval 실측 데이터를 통해 실제 빛의 세기와 분포($E_v$)를 학습

**주요 전략:**

| 항목 | 설정 |
|------|------|
| **데이터** | Laval train + 사전 계산한 (w, s) 짝 |
| **S2R-Adapter** | Stage 1의 $G$ 가중치 동결, 어댑터만 학습 |
| **DTAM** | 활성화 (ON) - $T_{onset}=300$, $T_{peak}=1,000$ $cd/m^2$ |
| **사전 파일럿** | $\lambda_{GAN}$ 1.0과 0.1 비교 ([학습 가이드](../training/guide.md) 6.5절) |
| **길이** | 1,000 kimg(이미지 100만 장), val의 `physval_delta_ev`로 스냅샷 선택 |

**손실 함수:**

$$\mathcal{L}_{Total} = \lambda_{Phys} \mathcal{L}_{Phys} + \lambda_{Consist} \mathcal{L}_{Consist} + \lambda_{GAN} \mathcal{L}_{GAN}$$

가중치의 기본값은 차례로 1.0, 0.5, 1.0이며, $\lambda_{GAN}$은 파일럿으로 정한다.

| 손실 | 역할 |
|------|------|
| $\mathcal{L}_{Phys}$ | 사전 계산한 $(w_i, s_i)$로 만든 예측 $s_i \cdot G(w_i)$와 정답 사이의 DTAM 가중 PU21 L1 손실 |
| $\mathcal{L}_{Consist}$ | 같은 $w$에서 Stage 1 모델과의 구조적 차이를 제한 |
| $\mathcal{L}_{GAN}$ | 기본 적대적 손실 |

**결과물:** Checkpoint-Final

---

### Milestone 5: 검증 파이프라인 및 추론

**목표:** NFoV 입력에서 evalglare 분석이 가능한 결과물 생성

**실행 프로세스:**

| 단계 | 작업 | 설명 |
|------|------|------|
| 1 | **입력 배치** | NFoV HDR을 ERP에 inverse mapping |
| 2 | **Inversion** | 입력 영역만 비교해 $w$, $s$ 추정, 입력 맞춤 튜닝(PTI 등, 선택) |
| 3 | **생성** | $s \cdot G(w)$ 생성 후 입력 영역을 실측값으로 덮어씀 (끌 수 있음) |
| 4 | **크롭** | 시선 방위 기준 전방 180° 영역 ($512 \times 512$) |
| 5 | **초해상도** | $1024 \times 1024$ (SwinIR, 블록별 평균 휘도를 입력과 일치) |
| 6 | **변환** | Angular Fisheye (-vta) 투영 |
| 7 | **저장** | Radiance HDR. `VIEW= -vta -vv 180 -vh 180`, 179 계수 반영 |
| 8 | **DGP 산출** | evalglare 실행 (사용자) |

---

### Milestone 6: 최종 평가

**목표:** 정량적 평가를 통한 모델 성능 검증

#### 정량적 평가

`evaluate_physical.py`로 Laval test에서 측정한다.

| 지표 | 설명 | 목표 |
|------|------|------|
| **$\Delta E_v$** | 수직 조도 오차율 | < 10% (구조 정보 없이 추정한 기준 오차는 중앙값 32.5~38.2%) |
| **$RMSE_{trans}$** | 전이 구간 (300~1,000 $cd/m^2$) 복원 정확도 | 최소화 |
| **DGP 차이** | 예측과 정답 DGP의 차이(절댓값의 중앙값, 상위 10% 경계). 정답 $E_v$가 380 lx 이상인 시점은 따로 집계 | 최소화 |
| **DGP Class Accuracy** | 눈부심 등급 (Imperceptible ~ Intolerable) 분류 정확도. test의 99.4%가 한 등급이라 보조로 사용 | 최대화 |
| **PU21-PSNR** | 지각적 품질 지표. 고정 peak 595.39 | 기존 대비 향상 |

HDR-VDP-3 Q-Score와 Blender IBL 렌더링 비교는 현재 구현 범위 밖이다.

#### 저조도와 천장 광원 점검

Stage 1의 합성 데이터는 위쪽에 광원이 보이는 이미지만 남겼다. 이 때문에 $G$가 어두운 장면을 지나치게 밝히거나 없는 천장 광원을 만들어 낼 수 있다. Laval test 310장에서 아래 두 그룹을 뽑아 나머지 이미지와 비교한다.

| 그룹 | 조건 (정답 기준) | 장수 | 확인 항목 |
|------|------|------|------|
| **저조도** | 4방향 평균 $E_v$가 30 lux 미만 | 62 | 부호 있는 $\Delta E_v$ 중앙값 |
| **천장 광원 없음** | 위쪽(앙각 30° 이상)의 밝은 영역이 전체 구면의 0.005% 미만 | 63 | 부호 있는 $\Delta E_v$ 중앙값, 가짜 천장 광원 비율 |

- **밝은 영역:** 휘도가 이미지 중앙값의 10배 이상인 픽셀
- **과추정 판정:** 그룹의 부호 있는 $\Delta E_v$ 중앙값이 0보다 크고, 나머지 이미지의 중앙값보다도 큰 경우. 나머지보다 크지만 0 이하면 덜 어둡게 추정한 것이므로 과추정으로 보지 않음
- **가짜 천장 광원 비율:** 천장 광원 없음 그룹에서 예측이 위 조건을 벗어난 비율
- **30 lux의 근거:** test의 하위 20%. 저녁 가정 거실의 눈 위치 조도(중앙값 23 lux, [30명 실측](https://www.energy.gov/sites/prod/files/2018/07/f53/Home%20Nighttime%20Light%20Exposures.pdf))가 이 구간에 포함
- **그룹의 특징:** 두 그룹은 26장이 겹침. 천장 광원 없음 그룹에서 40장을 눈으로 확인하니, 머리 위에 크게 켜진 조명은 없고 창, 스탠드, 먼 조명, 옆방 불빛으로 밝은 장면

부호 있는 $\Delta E_v$는 `metrics.csv`의 `delta_ev_signed`를 쓰고, 저조도 그룹은 `ev_gt`로 나눈다. 가짜 천장 광원은 예측 파노라마에 같은 조건을 적용해 판정한다. 평가 코드가 저장하는 `pred/*.hdr`은 방향별 전방 180° 어안이라 이 조건을 그대로 적용할 수 없으며, 집계 코드는 아직 없다.

---

## 4. 요약 타임라인

```
M1: 인프라 구축     →  M2: 모델 수정
        ↓                    ↓
   데이터 선별         softplus 헤드
   FP32 환경 설정      D 로그 도메인
        ↓                    ↓
    pseudo-HDR 변환 (사용자), ingest
                  ↓
          M3: Stage 1 학습
         구조 학습, DTAM OFF
                  ↓
Stage 1 가중치 평가, Inversion 짝 계산
                  ↓
 손실 가중치 파일럿, M4: Stage 2 학습
       S2R-Adapter, DTAM ON
                  ↓
        M5: 검증 파이프라인
                  ↓
       M6: 최종 평가 및 검증
```
