# Stylelight_edit

보정된 HDR 사진 한 장(23mm, 수직 화각 55.1°)으로 실내 360° HDR 파노라마를 추정하고, evalglare로 DGP를 계산할 원형어안 `.hdr`을 만든다. 기준은 보기 좋음이 아니라 휘도(cd/m²)다.

## 진행 순서

pseudo-HDR 변환(사용자) → ingest 파일럿 → 전량 ingest → 5090 확인 → Stage 1 → inversion 짝 → λ_gan 파일럿 → Stage 2 → 평가 → evalglare(사용자)

**현재 위치 (2026-12-25):** 코드와 선별 완료, pseudo-HDR 전량 변환 전. 학습된 가중치 없음.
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
- 다운스케일은 로그 도메인으로 통일한다. "피크 보존"이라고 쓰지 않는다.
- pseudo-HDR 변환은 panoLANet + 포화부 합성이며 사용자가 직접 한다.
- 기울기 증강과 ADA는 쓰지 않는다. 노출 증강은 실사 HDR에만 한다.
- `ingest`의 `--force`는 실패한 게이트가 하이라이트뿐일 때만 쓴다.

## 실제 Stage 1 G가 나온 뒤 판단할 것

λ_gan, `--w_radius`, `--tune`, `--sr`, TTA, DTAM 파라미터.
소형 G 수치는 동작 확인용이다. 성능으로 인용하거나 기본값을 바꾸는 근거로 쓰지 않는다.

## 규칙

- 관련 문서를 읽은 뒤에 코드를 고치거나 설계를 제안한다.
- 수치나 동작이 바뀌면 위 표의 담당 문서를 먼저 고치고, 같은 내용이 있는 다른 문서와 README도 맞춘다.
- 테스트: `python -B -m pytest tests -q` (`__pycache__`가 git에 추적되므로 `-B` 필수)

## 기록 위치

저장소를 새로 클론한 사람이나 클라우드에서도 필요한 내용은 저장소에, 아니면 자동 메모리에 둔다.

- **`CLAUDE.md`:** 현재 위치, 문서 지도, 확정된 결정, 작업 규칙
- **`docs/`:** 수치, 절차, 설계 근거, 측정 결과
- **자동 메모리:** 결정하게 된 경위, 사용자가 선호하는 작업 방식, 이 PC의 경로와 제약

수치는 docs에만 적고 메모리에는 문서 위치만 남긴다. 서로 다르면 docs를 따르고 메모리를 고친다.
