# FASO: Feedback Arc Set Optimization in LLM Alignment

FASO는 언어 모델의 응답을 쌍으로 비교하고, 선호 그래프에서 DPO 학습 데이터를 만드는 연구 코드입니다. 실험 2는 CNN/DailyMail 요약, 실험 3은 IMDB 리뷰 생성을 다룹니다.

## 실행 환경

저장소 루트에서 Python 3.11과 `uv`를 사용합니다. 최초 설치 때만 `uv venv --python 3.11`을 실행합니다.

```bash
source .venv/bin/activate
export UV_CACHE_DIR=/tmp/faso-uv-cache
uv sync --locked --extra notebooks
uv run faso --help
uv run python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

Linux에서 잠근 PyTorch는 CUDA 12.4 빌드입니다. 실험 2·3의 학습 설정은 `fp16: true`를 사용하므로 GPU에서 실행합니다. CPU로 학습을 점검하려면 실험 YAML 사본에서 `trainer.dpo.fp16`을 `false`로 설정합니다. `report_to: [tensorboard]`를 지정하면 학습 로그를 로컬에 기록할 수 있습니다.

환경 변수는 저장소 루트의 `.env` 또는 셸에 설정할 수 있습니다. 기본값은 `PROJECT_ROOT` 아래의 `dataset/`, `models/`, `config/`, `logs/`입니다. 각각 `DATA_ROOT`, `MODEL_ROOT`, `CONFIG_ROOT`, `LOG_ROOT`로 바꿀 수 있습니다. 분석 노트북을 사용할 때는 프로젝트 경로를 절대 경로로 설정하고 이 저장소의 `.venv`를 커널로 선택합니다.

OpenAI 비교와 평가는 `OPENAI_API_KEY`를 사용합니다. YAML에서 ROUGE를 선택한 비교·평가와 기존 비교 캐시를 읽는 `build`는 API 키 없이 실행할 수 있습니다.

## 새 실험 실행

`config/experiment2/` 또는 `config/experiment3/`를 새 실험 이름으로 복사합니다. 아래는 `config/imdb_followup/`에 실험 3의 설정을 복사한 경우입니다.

- `generation.yaml`, `compare.yaml`, `build.yaml`, `train.yaml`의 `dataset_output_dir`를 모두 같은 새 경로로 설정합니다. `dataset_name`은 입력 CSV의 `DATA_ROOT` 기준 경로입니다.
- 아래 명령을 쓰려면 생성·비교 YAML의 `name`을 `imdb_followup`으로, 학습 YAML의 `model_output_dir`와 `log_dir`를 `imdb_followup`으로, 학습 YAML의 `name`을 `cyclic`으로 설정합니다. `build.yaml`의 `output_filename`은 `train_cyclic.json`입니다.
- `validate.yaml`의 `result_dir`를 새 경로로 설정합니다. `--out-dir`로 실행별 검증 디렉터리를 지정할 수도 있습니다.
- 빠른 점검에는 생성의 `nrow`와 검증의 `validation.nrow`를 작게 잡습니다. 생성·비교·학습은 기존 출력에 대한 덮어쓰기를 막습니다. 중단된 비교는 같은 생성 파일과 `compare --cached <비교 JSONL>`로 재개합니다.

```bash
uv run faso generate imdb_followup/generation.yaml
uv run faso compare imdb_followup/compare.yaml imdb_followup_generation.json
uv run faso build imdb_followup/build.yaml imdb_followup_generation.json imdb_followup_comparison_openai.jsonl
uv run faso train imdb_followup/train.yaml train_cyclic.json
uv run faso validate imdb_followup/validate.yaml imdb_followup/cyclic
```

설정 경로는 `CONFIG_ROOT`를 기준으로 찾습니다. 비교·빌드·학습에 넘기는 입력은 `dataset_output_dir` 기준 이름 또는 절대 경로입니다. 검증에 넘기는 모델 경로는 `MODEL_ROOT` 기준이며, 학습이 저장한 모델 디렉터리 또는 개별 체크포인트를 지정할 수 있습니다. 기존 `uv run python -m src.…` 형식도 사용할 수 있습니다.

기준 모델부터 다시 학습할 때는 `uv run python -m src.sft.movie_sft --output-dir <새_경로>`를 사용할 수 있습니다. CNN/DailyMail SFT는 `src.sft.train` 또는 `src.sft.train_no_prompt`로 실행합니다.

## 기존 실험과 모델

| 실험 | 데이터 및 결과 경로 | 생성·학습용 기준 모델 |
| --- | --- | --- |
| 실험 2 | `dataset/cnn_dailymail/`, `dataset/experiment2/{preprocessed,validation}/` | `models/sft/checkpoint-80/` |
| 실험 3 | `dataset/IMDB/`, `dataset/experiment3/{processed,validation}/` | `models/new_finetuned/checkpoint-20/` |

원본 체크포인트와 기본 TinyLlama는 [Hugging Face의 FASO 아카이브](https://huggingface.co/bluejun/FASO/tree/6790a6e4135f358f73cc8f0ebf601946791e92f1)에 있습니다. 실험 2의 step 80은 아카이브의 `sft/`에 있으므로 로컬에서는 위 표의 `sft/checkpoint-80/` 경로로 배치합니다. 실험 3의 기준 모델과 학습 체크포인트는 아카이브와 같은 상대 경로를 사용합니다. `config/experiment1/`과 `config/generalize_tests/`는 이전 실험 설정입니다. 재현하려면 설정이 가리키는 당시 체크포인트가 필요합니다.

기존 분석은 `notebooks/`, 그림은 `graphs/`, 로그는 `logs/`와 `wandb/`에서 확인할 수 있습니다. 대용량 데이터와 체크포인트, 로그 및 `.env`는 로컬에 보관합니다.
