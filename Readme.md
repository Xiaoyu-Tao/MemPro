# MemCast++

MemCast builds a memory of historical time series patterns and forecasting experience. The default entry points now use a single progressive trajectory: a numerical base forecast, three retrieval-and-state-update stages, and executable law verification with at most one repair. The evaluation code reads the saved trajectory and computes errors against the observed target.

[Paper](https://arxiv.org/abs/2602.03164)

## Supported workflows

| Workflow | Dataset | Target | Lookback | Forecast horizon | Test stride |
| --- | --- | --- | ---: | ---: | ---: |
| Short-term electricity price forecasting (EPF) | NP | `OT` | 168 | 24 | 24 |
| Long-term forecasting (ETTh) | ETTh1 | `OT` | 96 | 96 | 24 |

The default forecast entry points use the first 80% of each series as the pre-test period. Test windows start with the first forecast at the 80% boundary. Both workflows default to 30 test windows.

## Setup

Run the commands from the repository root using Bash and Python 3.10. Create a Python environment and install the packages used by the main workflow.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas matplotlib scikit-learn tqdm python-dotenv openai torch
~~~

### Data

Place the experiment CSVs under `datasets/`. Preserve the original column names, time order, and covariates.

~~~text
datasets/
├── NP.csv
└── ETTh1.csv
~~~

Each CSV needs a `date` column and an `OT` target column. Other numeric columns are available as historical context. Future covariates are included only for columns whose names contain `forecast`, or columns explicitly listed in `MEMCAST_KNOWN_FUTURE_COVARIATES` (comma separated; an empty value disables all future covariates). Do not list future observations that are unavailable at prediction time. In particular, ETTh load measurements are historical context by default.

For small-model numerical anchors, place matching `history.npy` and `pred.npy` files under `SmallModelPred/NP/` and `SmallModelPred/ETTh1/`. Files must use the original data scale, with shape `(samples, lookback)` and `(samples, horizon)` respectively (a trailing singleton channel is also accepted). Sample order must match the test windows, starting at the 80% forecast boundary, stride 24. History mismatch, missing alignment history, or incomplete forecasts are errors.

Optional `train_history.npy` and `train_pred.npy` in the same folder provide training prior entries, ordered by training-window starts `0, 24, ...` with the full target horizon before the 80% boundary. When forecasts are absent, the minimal implementation uses an explicitly labelled 24-step seasonal-naive forecaster; it does not train TimeXer. This fallback is a runnable baseline, not a reproduction of the paper's default base model.

### API configuration

Create a private `.env` file at the repository root. Fill in the URL, key, and model IDs from your OpenAI-compatible provider. The reasoning and text models must support chat completions, and the multimodal model must accept image inputs for memory construction.

~~~dotenv
OPENAI_BASE_URL='https://your-provider.example/v1'
OPENAI_API_KEY='your-api-key'
DEEPSEEK_REASONER_MODEL='your-reasoning-model'
DEEPSEEK_CHAT_MODEL='your-chat-model'
DEEPSEEK_MULTIMODAL_MODEL='your-vision-model'
OPENAI_EMBEDDING_MODEL='text-embedding-3-small'
# Optional separate provider for Context/Wisdom text embeddings:
# EMBEDDING_BASE_URL='https://your-embedding-provider.example/v1'
~~~

The embedding endpoint must support embeddings. Context/Wisdom memory texts are embedded and cached on the first run; subsequent samples embed only their two state-dependent queries. Embedding failures are reported instead of silently switching representation spaces.

## Run the experiments

### 1. Build the memory

~~~bash
MEMCAST_NUM_SAMPLES=30 bash scripts/accumulation/build_memory.sh
~~~

This script builds memory for NP and ETTh1. It renders historical and test windows, converts the images to text, generates initial historical forecasts, and summarizes forecasting experience. It writes its working files under `Memory/`. If a matching memory and the required visual analyses are already present, start at the forecasting step.

The progressive entry points reuse training-derived summaries for Wisdom and build their other memory banks directly from complete windows in the first 80% of the CSV. They do not require test image analyses. Training bank data and text embeddings are cached under `Memory/progressive/`; test states are stored only in result files, not added to training memory. If training Wisdom summaries are absent, that bank is empty and recorded as missing evidence rather than fabricated.

### 2. Forecast and evaluate NP

~~~bash
bash scripts/short_term/NP.sh
bash scripts/evaluate/EPF.sh
~~~

The forecast script calls `entry/EPF/EPF_168_24_image_fixed_order.py`, which uses `utils/progressive_pipeline.py`. The evaluation script calls `evaluate/EPF/evaluate_EPF_uqmem.py` and reads the generated trajectory.

### 3. Forecast and evaluate ETTh1

~~~bash
bash scripts/long_term/ETTh.sh
bash scripts/evaluate/ETTh.sh
~~~

The forecast script calls `entry/ETTh/ETTh_96_96_image_fixed_order.py`. The evaluation script calls `evaluate/ETTh/evaluate_ETT_uqmem.py`.

### One-instance reasoning

1. Initialize `B0` from the aligned small-model forecast, or the labelled seasonal-naive fallback.
2. Retrieve Top-3 Pattern entries and Top-3 Prior entries by standardized historical-window features; update the full numerical state to `B1`.
3. Retrieve Top-3 Context entries using current contextual conditions and `B1` concerns; update to `B2`.
4. Retrieve Top-3 Wisdom entries using the current conditions, forecast summary, adjustment and concerns; update to `B3`.
5. Check applicable laws. Return immediately if valid; otherwise request one correction and check again. Persist any unresolved violations.

Context and Wisdom search their own full training banks, independently of the Pattern matches. Each LLM update returns JSON with `forecast`, `adjustment`, `context_summary` and `concerns`. Forecast length and finite values are validated. Invalid structured updates retain the previous valid state and are logged. The base anchor, per-stage retrieval queries/evidence, input/output states and final verification are saved alongside the legacy `answer` and `parsed_prediction` fields.

There are three reasoning calls per trajectory, plus at most one law repair, and two query embedding calls when text banks are nonempty. The previous Cosine/DTW-by-temperature six-candidate loop is not used by these default entry points. The earlier implementations in `main/*/*_few_shot_reasoning_fixed_order.py` remain available separately.

The minimal built-in laws check horizon length and finite numeric values. Optional domain rules can be placed at `Memory/laws/{domain}/{data_name}.json`; rules must have explicit applicability and executable constraints. No blanket non-negativity rule is imposed on electricity prices.

### Offline checks

~~~bash
python -m unittest discover -s tests -v
~~~

These checks use simulated models/embeddings and synthetic time series; they do not call providers or measure forecasting accuracy.

### Sample counts

`MEMCAST_NUM_SAMPLES` controls both forecasting entry points and ETTh1 evaluation. Set the same value for ETTh1 forecasting and evaluation when using a custom count. NP evaluation currently scans the first 30 test windows. The memory build command above sets 30 for the ETTh1 initial historical forecast step, whose standalone default is 10.

## Outputs

| Artifact | NP | ETTh1 |
| --- | --- | --- |
| Candidate trajectories | `results/EPF/result_uq/NP/` | `results/ETTh/result_uq/ETTh1/` |
| Selected trajectories | `results/EPF/result_best/NP/` | `results/ETTh/result_best/ETTh1/` |
| Evaluation summary | `results/EPF/result_uq/NP_evaluation_results_uqmem.json` | `results/ETTh/result_uq/ETTh1_evaluation_results_uqmem.json` |

The summaries report MSE, MAE, mean per-window RMSE, and the number of valid evaluated windows. Check that `OT` contains metrics and that `num_samples` matches the intended evaluation count. An `OT` value of `null` means the evaluator found no valid predictions.

For evaluation with predictions outside the default folder, set `MEMCAST_RESULT_DIR` to the candidate directory. Set `MEMCAST_OUTPUT_FILE` to customize the metrics file path.

## Repository layout

| Path | Purpose |
| --- | --- |
| `scripts/` | Commands for memory construction, forecasting, and evaluation |
| `entry/` | Python entry points for the EPF and ETTh workflows |
| `main/` | Visualization, memory construction, retrieval, and forecasting logic |
| `evaluate/` | Trajectory selection and metric computation |
| `prompt/` | Memory extraction and refinement prompts |
| `utils/` | API clients, evidence preparation, and metric utilities |

## Citation

~~~bibtex
@article{tao2026memcast,
  title={MemCast: Memory-Driven Time Series Forecasting with Experience-Conditioned Reasoning},
  author={Tao, Xiaoyu and Cheng, Mingyue and Guo, Ze and Yu, Shuo and Liu, Yaguo and Liu, Qi and Wang, Shijin},
  journal={arXiv preprint arXiv:2602.03164},
  year={2026}
}
~~~
