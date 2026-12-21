# FASO: Feedback Arc Set Optimization in LLM Alignment

이 레포는 이제 실험용 스크립트 모음이 아니라, Hydra 기반 단일 CLI로 실험을 조합하고 추적하는 연구용 프로젝트 구조를 기준으로 사용한다.

## Structure

- `src/faso/`: 설치 가능한 메인 패키지
- `src/faso/cli.py`: 단일 실행 entrypoint
- `src/faso/tasks/`: `generate`, `compare`, `build`, `train`, `validate`
- `src/faso/core/`: 기존 모델/비교/학습 핵심 로직
- `configs/`: Hydra config tree
- `runs/`: 실행별 config snapshot, dependency snapshot, git metadata
- `dataset/experiments/`: 생성물, 비교 결과, 학습 데이터셋, 검증 결과

## Environment

프로젝트 내부 venv를 활성화한 뒤 `uv`를 사용하는 것을 기준으로 한다.

```bash
source .venv/bin/activate
UV_CACHE_DIR=/tmp/uv-cache uv sync
```

`uv` 캐시는 이 환경에서 `/tmp/uv-cache`로 두는 편이 안전하다.

## Entrypoint

기본 실행 방식:

```bash
source .venv/bin/activate
UV_CACHE_DIR=/tmp/uv-cache uv run faso task=generate experiment=experiment2 recipe=acyclic_reason_deterministic
```

다른 stage 예시:

```bash
source .venv/bin/activate
UV_CACHE_DIR=/tmp/uv-cache uv run faso task=compare experiment=experiment2
UV_CACHE_DIR=/tmp/uv-cache uv run faso task=build experiment=experiment2 recipe=acyclic_reason_kahn
UV_CACHE_DIR=/tmp/uv-cache uv run faso task=train experiment=experiment2 recipe=acyclic_reason_kahn
UV_CACHE_DIR=/tmp/uv-cache uv run faso task=validate experiment=experiment2 recipe=acyclic_reason_kahn
```

## Config Model

Hydra config는 세 축으로 분리했다.

- `experiment`: 데이터셋, 기본 모델, generation/scoring/validation 설정
- `recipe`: preference graph 구성 방식과 trainer 설정
- `task`: 현재 실행 stage와 stage별 입출력 옵션

즉 실험군과 학습 레시피를 독립적으로 조합할 수 있다.

## Reproducibility

각 실행은 `runs/...` 아래에 다음을 저장한다.

- resolved Hydra config
- git commit / branch / working tree 상태
- Python/dependency snapshot
- canonical artifact 복사본

랜덤 시드는 `seed` 설정 하나로 중앙 관리된다.
