# Stylelight_edit

보정된 HDR 사진 한 장(풀프레임 환산 23mm, 가로 4:3, 수직 화각 58.9°)으로 실내 360° HDR 파노라마를 추정하고, evalglare로 DGP를 계산할 원형어안 `.hdr`을 만든다. 기준은 보기 좋음이 아니라 휘도(cd/m²)다.

## 진행 순서

pseudo-HDR 변환(사용자) → 전량 ingest → 5090 확인 → Stage 1 → Stage 1 가중치 평가 → inversion 짝 → λ_gan 파일럿 → Stage 2 → 평가 → evalglare(사용자)

**현재 위치 (2026-12-27):** 코드, 선별, pseudo-HDR 전량 변환, 전량 ingest 완료 (하이라이트 게이트만 미달, 감수). 5090 확인 전. 학습된 가중치 없음.
단계가 바뀌면 이 줄과 README의 "프로젝트 상태"를 고친다.

## 구성과 검증 상태

@../docs/implementation/result.md

## 작업 전에 읽을 문서

아래 경로는 저장소 맨 위 폴더 기준이다.

| 작업 | 문서 |
|------|------|
| Stage 1 선별, 변환, ingest, 증강 | `docs/training/data-stage1.md` |
| 학습, inversion, 추론, 평가 | `docs/training/guide.md` |
| 명령 옵션과 기본값 | `docs/training/cli-reference.md` |
| 설계 근거, 노출 정렬, 측정된 한계 | `docs/technical/integrated-report.md` |
| 물리 손실, DTAM | `docs/technical/dtam.md` |
| 어댑터, TTA | `docs/technical/s2r-adapter.md` |
| 최종 평가 기준, 저조도와 천장 광원 점검 | `docs/technical/milestones.md` M6 |
| 환경 설치와 오류 | `docs/getting-started/installation.md` |

`docs/implementation/plan.md`는 이력이다. 현재 설계의 근거로 쓰거나 갱신하지 않는다.

## 확정된 결정 (사용자 확인 없이 바꾸지 않는다)

- 최종 휘도는 `s × G(w)`. 입력 밖 휘도를 "보장한다"고 쓰지 않는다.
- 다운스케일은 로그 도메인으로 통일한다. 최종 출력에 덮어쓰는 사진 값만 선형 평균이다. "피크 보존"이라고 쓰지 않는다.
- `s`는 입력 영역의 로그 평균으로 맞추고, 값이 0인 픽셀은 뺀다. 사진 가장자리와 이어진 0(검은 테두리)은 비교와 덮어쓰기에서도 빼고, 안쪽의 0(그림자)은 남긴다. 추론의 구조 비교(VGG)는 사진 영역만 잘라 한다.
- pseudo-HDR 변환은 panoLANet + 포화부 합성이며 사용자가 직접 한다.
- 기울기 증강과 ADA는 쓰지 않는다. 노출 증강은 실사 HDR에만 한다.
- `ingest`의 `--force`는 실패한 게이트가 하이라이트뿐일 때만 쓴다. 먼저 `--force` 없이 실행해 실패 목록과 소스별 장수를 확인한다.
- 학습은 GPU 한 장만 지원한다.
- 값은 FP32로 저장하고 convolution과 행렬곱은 TF32로 계산한다. 학습, 짝 계산, 추론, 평가가 같은 설정(`torch_utils/misc.py`의 `set_tf32`)을 쓴다. FP16은 쓰지 않는다.

## 실제 Stage 1 G가 나온 뒤 판단할 것

λ_gan, `--w_radius`(짝 계산, 추론), 사진 영역 처리(`--tune none`/`pti`, 덮어쓰기), `--sr`, TTA, DTAM 파라미터. 시점과 판단 방법은 `docs/training/guide.md` 1.2절에 있다.
소형 G 수치는 동작 확인용이다. 성능으로 인용하거나 기본값을 바꾸는 근거로 쓰지 않는다.

## 규칙

- 관련 문서를 읽은 뒤에 코드를 고치거나 설계를 제안한다.
- 승인받은 계획에 없는 단계, 손실, 기본값을 넣거나 원래 설계의 단계를 끄기 전에 사용자에게 먼저 묻는다.
- 수치나 동작이 바뀌면 위 표의 담당 문서를 먼저 고치고, 같은 내용이 있는 다른 문서와 README도 맞춘다.
- 테스트: `python -B -m pytest tests -q` (`__pycache__`가 git에 추적되므로 `-B` 필수)

## 기록 위치

저장소를 새로 클론한 사람이나 클라우드에서도 필요한 내용은 저장소에, 아니면 자동 메모리에 둔다.

- **`CLAUDE.md`:** 현재 위치, 문서 지도, 확정된 결정, 작업 규칙
- **`docs/`:** 수치, 절차, 설계 근거, 측정 결과
- **자동 메모리:** 결정하게 된 경위, 사용자가 선호하는 작업 방식, 이 PC의 경로와 제약

수치는 docs에만 적고 메모리에는 문서 위치만 남긴다. 서로 다르면 docs를 따르고 메모리를 고친다.
