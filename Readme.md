# MemCast: Memory-Driven Time Series Forecasting with Experience-Conditioned Reasoning

MemCast builds a memory of historical time series patterns and forecasting experience. At inference time, it retrieves relevant examples, uses them to guide multi-round LLM reasoning, and generates candidate forecasts. The evaluation code selects a trajectory and computes errors against the observed target.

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

Each CSV needs a `date` column and an `OT` target column. The code also reads the other columns as dataset features. To reproduce the configuration with small-model reference forecasts, place the matching `history.npy` and `pred.npy` files under `SmallModelPred/NP/` and `SmallModelPred/ETTh1/`. Their sample order and history windows must match the corresponding forecasting inputs.

### API configuration

Create a private `.env` file at the repository root. Fill in the URL, key, and model IDs from your OpenAI-compatible provider. The reasoning and text models must support chat completions, and the multimodal model must accept image inputs for memory construction.

~~~dotenv
OPENAI_BASE_URL='https://your-provider.example/v1'
OPENAI_API_KEY='your-api-key'
DEEPSEEK_REASONER_MODEL='your-reasoning-model'
DEEPSEEK_CHAT_MODEL='your-chat-model'
DEEPSEEK_MULTIMODAL_MODEL='your-vision-model'
~~~

## Run the experiments

### 1. Build the memory

~~~bash
MEMCAST_NUM_SAMPLES=30 bash scripts/accumulation/build_memory.sh
~~~

This script builds memory for NP and ETTh1. It renders historical and test windows, converts the images to text, generates initial historical forecasts, and summarizes forecasting experience. It writes its working files under `Memory/`. If a matching memory and the required visual analyses are already present, start at the forecasting step.

### 2. Forecast and evaluate NP

~~~bash
bash scripts/short_term/NP.sh
bash scripts/evaluate/EPF.sh
~~~

The forecast script calls `entry/EPF/EPF_168_24_image_fixed_order.py`. The evaluation script calls `evaluate/EPF/evaluate_EPF_uqmem.py` and reads the generated candidate trajectories.

### 3. Forecast and evaluate ETTh1

~~~bash
bash scripts/long_term/ETTh.sh
bash scripts/evaluate/ETTh.sh
~~~

The forecast script calls `entry/ETTh/ETTh_96_96_image_fixed_order.py`. The evaluation script calls `evaluate/ETTh/evaluate_ETT_uqmem.py`.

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
