# S2R-Adapter 기술 문서

> Sim-to-Real Adapter: 2-브랜치 구조 기반 효율적 도메인 적응

---

## 1. 개요

S2R-Adapter는 합성(Synthetic) 데이터로 사전학습된 모델을 실측(Real) 데이터에 효율적으로 적응시키기 위한 어댑터 구조입니다. 원본 모델의 가중치를 동결하고, 소수의 학습 가능한 파라미터만 추가하여 도메인 간 차이를 보정합니다.

### 1.1 핵심 특징

| 특징 | 설명 |
|------|------|
| **2-브랜치 구조** | 공유 브랜치 + 전송 브랜치 (Transfer1 + Transfer2) |
| **효율성** | 512×1024 기준 학습 파라미터 약 260만 개 (전체의 7.9%) |
| **스케일 조절** | 일반 모드(고정/학습) 및 TTA 모드(동적) 지원 |
| **원본 보존** | 원본 모델 가중치 동결, 구조적 지식 유지 |

### 1.2 적용 대상

S2R-Adapter는 Generator synthesis의 **affine 레이어**(`SynthesisLayer`, `ToRGBLayer`의 `FullyConnectedLayer`)에 적용됩니다. 512×1024에서 23개 모듈입니다. 입력이나 출력 차원이 rank보다 작은 레이어에서는 rank를 그 차원으로 줄입니다.

---

## 2. 2-브랜치 구조

### 2.1 출력 공식

원본 affine 변환 $y = W_{orig} \cdot x + b_{orig}$에 대해, S2R-Adapter는 다음과 같이 출력을 변환합니다:

$$y_{adapted} = y_{shared} + \alpha_1 \cdot y_{transfer1} + \alpha_2 \cdot y_{transfer2}$$

### 2.2 공유 브랜치 (Share Branch)

| 항목 | 내용 |
|------|------|
| **구성** | 원본 Linear 레이어 (동결) |
| **수식** | $y_{shared} = W_{orig} \cdot x + b_{orig}$ |
| **역할** | Stage 1에서 학습된 구조적 지식 보존 |
| **학습** | 가중치 동결 (`requires_grad=False`) |

합성 데이터로 학습한 파노라마의 공간 구조, 창문 위치, 조명 배치 등의 특성을 유지합니다.

### 2.3 전송 브랜치 (Transfer Branch)

전송 브랜치는 두 개의 Low-Rank Adapter로 구성됩니다:

| 구성요소 | Rank | 수식 | 역할 |
|----------|------|------|------|
| **Transfer1** | r1=1 | $y_{transfer1} = B_1 \cdot A_1 \cdot x$ | 전역적 도메인 이동 (휘도 스케일 등) |
| **Transfer2** | r2=128 | $y_{transfer2} = B_2 \cdot A_2 \cdot x$ | 세밀한 도메인 적응 (공간별 특성) |

**초기화 전략:**

| 행렬 | 초기화 | 의미 |
|------|--------|------|
| $A$ (down) | `normal(std=1/r²)` | 입력 특성 압축 |
| $B$ (up) | `zeros` | 학습 시작 시 원본과 동일한 출력 보장 |

### 2.4 스케일링 계수 (α₁, α₂)

스케일링 계수는 두 전송 브랜치의 기여도를 조절합니다. 공유 브랜치에는 계수가 없습니다.

**일반 모드 (학습/추론)**

| 설정 | 사용 시점 | 설명 |
|------|----------|------|
| **고정값** | Stage 2 기본 | scale1=1.0, scale2=1.0 유지 |
| **학습 가능** | Stage 2 `--learn_scales` | 스케일도 옵티마이저에 포함 |
| **수동 설정** | 추론 | `set_adapter_scales()`로 직접 지정 |

**TTA 모드 (Test-Time Adaptation)**

추론 시점에 입력의 불확실성에 따라 동적으로 조절:

- $\alpha_1 = \alpha_1^{learned} \cdot (1 - U(x))$ : 전송 브랜치 1 감소
- $\alpha_2 = \alpha_2^{learned} \cdot (1 + U(x))$ : 전송 브랜치 2 강화

두 계수 모두 전송 브랜치에 곱하며, 조절은 이미지별 Generator 복사본에만 적용합니다.

---

## 3. 적용 방법

```python
# Generator에 S2R-Adapter 적용
apply_s2r_adapter_to_generator(G, r1=1, r2=128)

# 원본 가중치 동결
freeze_non_adapter_parameters(G)
```

학습에서는 `train_stage2.py`가 이 과정을 처리합니다.

- **teacher:** Stage 1 G의 동결 사본으로 $\mathcal{L}_{Consist}$를 계산합니다.
- **적용 대상:** G와 G_ema 모두에 어댑터를 넣습니다. 옵티마이저에는 어댑터 파라미터만 들어갑니다.
- **저장:** 체크포인트는 어댑터를 병합하지 않고 저장합니다. 필요하면 `merge_adapter_weights()`로 병합하며, 선형 레이어라 병합 전후의 출력이 같습니다.

---

## 4. 스케일 조절

### 4.1 수동 스케일 설정

```python
set_adapter_scales(G, scale1=0.8, scale2=1.2)
```

### 4.2 스케일 학습 활성화

```python
make_scales_learnable(G)
params = get_s2r_adapter_parameters(G)  # 스케일 포함
```

---

## 5. Test-Time Adaptation (TTA)

### 5.1 개요

TTA는 추론 시점에 입력의 불확실성을 측정하여 스케일링 계수를 동적으로 조절하는 기법입니다.

!!! info "TTA 사용 시나리오"
    - Laval 데이터로 파인튜닝된 모델은 TTA가 **불필요**합니다 (기본 off)
    - 학습에 사용되지 않은 새로운 도메인에서 추론할 때 **선택적으로** 활성화

### 5.2 불확실성 계산

입력에 증강을 적용해 각각 inversion하고, 증강을 되돌린 파노라마의 입력 밖 영역에서 로그 도메인 분산을 구합니다.

$$U(x) = \min\left(0.5, \; c \cdot \frac{\sum \sin\theta \, (1-m) \, \text{Var}(T(f_{aug}(x)))}{\sum \sin\theta \, (1-m)}\right)$$

| 기호 | 뜻 |
|------|------|
| $m$ | 입력 영역 마스크 |
| $f_{aug}(x)$ | 증강한 입력으로 복원한 뒤 증강을 되돌린 파노라마 |
| $T$ | 판별자 입력과 같은 로그 변환 |
| $\theta$ | ERP의 극각 (천정에서 잰 각) |
| $c$ | 민감도 상수 (1.0) |

로그 변환 없이 cd/m² 값을 그대로 쓰면 분산이 수만 단위가 되어 $U$가 항상 상한 0.5가 됩니다.

기본 증강은 Identity, 좌우 반전, 화이트밸런스 2종, 채널 순열입니다. 노출 증강은 노출 정렬이 상쇄하므로 뺐습니다.

### 5.3 임시 파인튜닝

스케일을 조절한 뒤 임시 정답 $m \cdot x + (1-m) \cdot G_{teacher}(w) \cdot s$에 맞춰 어댑터만 파인튜닝합니다. 원본 G는 바뀌지 않습니다. 구현은 `inference/tta.py`입니다. `--tta`로 켜며, 효과는 실제 새 도메인 데이터로 확인하지 못했습니다.

### 5.4 권장 설정

| 시나리오 | TTA | 비고 |
|----------|-----|------|
| Laval 파인튜닝 후 추론 | OFF | 기본 설정 |
| 새 도메인 추론 | ON | 불확실성 측정 후 동적 조절 |
| 빠른 추론 필요 | OFF | TTA는 N배 추론 비용 |

---

## 6. 요약

| 항목 | 설명 |
|------|------|
| **구조** | 2-브랜치 (공유 + 전송) |
| **전송 브랜치** | Transfer1(r1=1) + Transfer2(r2=128) |
| **학습 파라미터** | 전체의 7.9% (512×1024) |
| **스케일 모드** | 고정 / 학습 가능 / TTA 동적 조절 |

**권장 워크플로우**:

1. Stage 1: 합성 pseudo-HDR과 실사 HDR로 구조 학습
2. Stage 2: Laval로 S2R-Adapter 파인튜닝 (`--learn_scales`로 스케일 학습 선택)
3. 추론: 기본적으로 TTA off, 새 도메인에서만 선택적 활성화
