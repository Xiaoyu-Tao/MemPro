<h1 align="center">📈 MemPro<br>Memory-Driven Context-Aware Time Series Forecasting</h1>

<p align="center">
  <a href="#2-set-up-the-environment"><img alt="Python 3.10 or newer" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white"></a>
  <a href="https://proceedings.mlr.press/v306/tao26a.html"><img alt="MemCast at ICML 2026" src="https://img.shields.io/badge/MemCast-ICML%202026-2867B2"></a>
  <a href="utils/experiment_protocol.py"><img alt="10 benchmark datasets" src="https://img.shields.io/badge/Benchmarks-10-2EA44F"></a>
</p>

---

**MemPro** uses large language models to forecast time series with evidence from past forecasts and context available at prediction time. It builds on **MemCast** by updating a numerical forecast and using the intermediate state to guide the next retrieval.

> 📝 **MemPro manuscript**<br>
> *Memory-Driven Context-Aware Time Series Forecasting via Progressive Temporal Reasoning with State-Conditioned Evidence Retrieval*
>
> 📄 **Original MemCast paper** · [ICML 2026 proceedings](https://proceedings.mlr.press/v306/tao26a.html) · [arXiv](https://arxiv.org/abs/2602.03164)

---

## 🔍 Overview

- **MemCast** summarizes historical patterns, distills successful and failed reasoning strategies, and induces domain rules from training windows. It uses these memories to generate, select, and verify a forecast.
- **MemPro** starts from an initial numerical forecast. It retrieves future evolution priors and historical patterns to establish a baseline, then adjusts it with contextual evidence, refines it with reasoning wisdom, and verifies it against applicable rules.

<p align="center">
  <a href="assets/mempro-framework.png"><img src="assets/mempro-framework.png" alt="MemPro uses five evidence sources across prior-pattern initialization, context adjustment, wisdom refinement, and law verification." width="100%"></a>
</p>

---

## ✨ Key Features

- **State-conditioned retrieval.** MemPro combines a base retrieval score with a relevance bonus for the unresolved questions from the previous round.
- **Delayed confidence updates.** MemCast compares its forecast against a moving-average baseline after the full target window has been observed. It rewards entries used for forecasts with lower MSE.
- **Traceable predictions.** MemPro saves the starting forecast, retrieved evidence, ranking scores, intermediate states, and verification outcomes.
- **Short- and long-term benchmarks.** The runner supports ten datasets, independent validation-based tuning, and ablations for evidence sources and retrieval order.

---

## 🚀 Getting Started

### 1. Clone the repository

~~~bash
git clone --branch codex/progressive-memory-state git@github.com:Xiaoyu-Tao/Agentic-MemCast.git
cd Agentic-MemCast
~~~

### 2. Set up the environment

~~~bash
conda create -n mempro python=3.10
conda activate mempro
python -m pip install numpy pandas matplotlib scikit-learn tqdm python-dotenv openai torch
~~~

Create a `.env` file at the repository root. The runner defaults to `gpt-5` and requests up to 16,384 output tokens. Choose a gateway that accepts the configured model and sampling parameters.

~~~dotenv
OPENAI_BASE_URL=https://your-provider.example/v1
OPENAI_API_KEY=your-api-key
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
# EMBEDDING_BASE_URL=https://your-embedding-provider.example/v1
~~~

### 3. Prepare the data and base forecasts

Put the CSVs in `datasets/` with chronological timestamps in `date`, the target on its original scale, and the original covariate names. The [dataset registry](utils/experiment_protocol.py) lists the expected filenames and targets. The runner uses numeric columns containing `forecast` as known future context by default. Set `MEMCAST_KNOWN_FUTURE_COVARIATES` to an explicit comma-separated list when additional values are available at prediction time.

**You can use a base forecasting model of your choice with MemPro.** Export its aligned lookback and forecast arrays to `<artifacts>/SmallModelPred/<dataset>/`. Use the original scale and order rows by stride-24 window start or forecast origin. To switch base models, point `--artifacts` to a directory containing the selected model's exports and the memory built for the same data split.

| Windows | Lookback array | Forecast array |
| --- | --- | --- |
| All complete training windows | `train_history.npy` | `train_pred.npy` |
| Validation, when tuning | `val_history.npy` | `val_pred.npy` |
| Test | `history.npy` | `pred.npy` |

### 4. Build memory and forecast

~~~bash
python -m scripts.run_experiment build-memory ETTh1 --artifacts PaperArtifacts/default

python -m scripts.run_experiment run ETTh1 --method mempro \
  --artifacts PaperArtifacts/default --output PaperResults/ETTh1/mempro
~~~

For MemCast, use `--method memcast` and a separate output directory. For a MemPro diagnostic run with seasonal-naive fallback, pass `--allow-seasonal-naive`. Use a fresh artifact root when rebuilding memory for the same dataset under another split.

---

## 📊 Experiments

| Setting | Datasets | Lookback → horizon | Train / validation / test when tuning |
| --- | --- | --- | --- |
| Short-term | NP, PJM, BE, FR, DE | 168 → 24 | 70% / 10% / 20% |
| Long-term | ETTh1, ETTm1, Windy Power, Sunny Power, MOPEX | 96 → 96 | 60% / 20% / 20% |

Each complete forecast window advances by 24 observations. Without tuning, the runner builds memory from the first 80% and forecasts the remaining test windows.

### Tune a method on its validation set

~~~bash
printf '%s\n' '[{"k": 1}, {"k": 3}, {"k": 5}, {"k": 7}]' > grid.json

python -m scripts.run_experiment build-memory NP --validation-split \
  --artifacts PaperArtifacts/tuning

python -m scripts.run_experiment run NP --method memcast --grid grid.json \
  --artifacts PaperArtifacts/tuning --output PaperResults/NP/memcast
~~~

The runner selects hyperparameters by validation MSE for each method and dataset, records them in `validation_selection.json`, and keeps them fixed during testing. Validation and test use memory built from the training partition. By default, three independent test runs produce per-run trajectories and metrics, and `summary.json` reports the mean and sample standard deviation of original-scale MSE and MAE.

### Reproduce an ablation

| Ablation or sweep | Flags |
| --- | --- |
| MemPro fixed retrieval | `--fixed-retrieval` passes an empty question set in every round |
| Evidence sources | `--without` followed by any of `pattern prior context wisdom law` |
| MemPro retrieval order | `--retrieval-order context-first`, `wisdom-first`, or `reverse` |
| MemCast confidence adaptation | `--no-confidence-adaptation` |
| MemCast trajectory aggregation | `--aggregation mean` or `--aggregation single` |
| MemCast input context | `--input-context static`, `dynamic`, or `none` |
| Retrieval volume, sampling, and LLM backbone | `--k`, `--trajectories`, `--temperature`, and `--llm-model` |

MemCast supports removal of patterns, wisdom, and laws. Keep the validation-selected settings and use a fresh output directory for each variant. MemPro logs cosine similarity plus confidence as the base score and the maximum positive question-to-entry cosine similarity as the bonus. MemCast defaults to a cosine weight of 0.5, a DTW scale of 1.0, and a moving-average window of 24 observations. Memory construction uses a training-error quantile of 0.4 by default.

<details>
<summary>Reproduction notes and legacy scripts</summary>

The available MOPEX copy has 192 duplicate records. Pass `--deduplicate-identical-rows` to both commands for a chronological run with 12,048 unique records. Matching the manuscript's 12,240-row setting requires the corresponding data version or preprocessing protocol. The archived ETTh1 case and external baselines require their original inputs and configurations.

The earlier NP and ETTh1 scripts remain available for legacy artifacts. They use their original `Memory/` and `results/` layouts.

~~~bash
MEMCAST_NUM_SAMPLES=30 bash scripts/accumulation/build_memory.sh

bash scripts/short_term/NP.sh
bash scripts/evaluate/EPF.sh

bash scripts/long_term/ETTh.sh
bash scripts/evaluate/ETTh.sh
~~~

</details>

---

## 🧪 Offline Tests

~~~bash
python -m unittest discover -s tests -v
~~~

The tests exercise chronological splits, retrieval, confidence updates, and forecast validation with simulated models and embeddings.

## 📝 Citation

To cite the original MemCast work, use its proceedings entry. [PMLR](https://proceedings.mlr.press/v306/tao26a.html)

~~~bibtex
@inproceedings{pmlr-v306-tao26a,
  title     = {{M}em{C}ast: Memory-Driven Time Series Forecasting with Experience-Conditioned Reasoning},
  author    = {Tao, Xiaoyu and Cheng, Mingyue and Guo, Ze and Yu, Shuo and Liu, Yaguo and Liu, Qi and Wang, Shijin},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  pages     = {119553--119569},
  year      = {2026},
  url       = {https://proceedings.mlr.press/v306/tao26a.html}
}
~~~
