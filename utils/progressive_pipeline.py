"""Single-trajectory forecast entry shared by the NP and ETTh workflows."""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from utils.progressive_memory import prepare_memory, seasonal_naive, summarize_context
from utils.progressive_reasoning import run_progressive_reasoning


def _known_future_columns(columns):
    """Observed future covariates must be explicitly opted in, never inferred."""
    configured = os.getenv("MEMCAST_KNOWN_FUTURE_COVARIATES")
    if configured is None:
        return [name for name in columns if "forecast" in name.lower()]
    names = [name.strip() for name in configured.split(",") if name.strip()]
    unknown = set(names) - set(columns)
    if unknown:
        raise ValueError(f"Unknown known-future covariates: {sorted(unknown)}")
    return names


def _load_base_forecast(root, data_name, number, history, horizon, *, phase="test", required=False):
    folder = root / "SmallModelPred" / data_name
    prefix = "" if phase == "test" else "val_"
    pred_path, history_path = folder / f"{prefix}pred.npy", folder / f"{prefix}history.npy"
    if not pred_path.exists():
        if required:
            raise FileNotFoundError(f"TimeXer export required: {pred_path}")
        return seasonal_naive(history, horizon), "seasonal_naive_24"
    if not history_path.exists():
        raise ValueError(f"{pred_path} requires history.npy to verify sample alignment")
    predictions = np.load(pred_path, mmap_mode="r", allow_pickle=False)
    histories = np.load(history_path, mmap_mode="r", allow_pickle=False)
    if number >= len(predictions) or number >= len(histories):
        raise ValueError(f"Small-model sample {number} is out of range for {data_name}")
    reference = np.asarray(histories[number], dtype=float).reshape(-1)
    current = np.asarray(history, dtype=float)
    if reference.shape != current.shape or not np.allclose(reference, current, atol=1e-5, rtol=1e-5):
        raise ValueError(f"Small-model history does not match {data_name} sample {number}")
    prediction = np.asarray(predictions[number], dtype=float).reshape(-1)
    if prediction.size != horizon or not np.isfinite(prediction).all():
        raise ValueError(f"Small-model prediction must contain exactly {horizon} finite values")
    return prediction.tolist(), "precomputed_small_model"


def forecast_inputs(data, start, stop, horizon, *, domain, data_name, attr, input_context="full"):
    """Construct an inference sample without passing target-window values."""
    history = data.iloc[start:stop][attr].to_numpy(dtype=float)
    if not np.isfinite(history).all():
        raise ValueError("Current target history contains non-finite values")
    covariates = [column for column in data.select_dtypes(include="number").columns if column != attr]
    known_future = _known_future_columns(covariates)
    if input_context not in {"full", "static", "dynamic", "none"}:
        raise ValueError(f"Unsupported context input: {input_context}")
    sections = []
    if input_context in {"full", "static"}:
        sections.append(f"Domain: {domain}; dataset/region: {data_name}; target: {attr}.")
    if input_context in {"full", "dynamic"}:
        description = summarize_context(
            data.iloc[start:stop][["date"] + covariates],
            data.iloc[stop:stop + horizon][["date"] + known_future],
            domain=domain, data_name=data_name, attr=attr, covariate_columns=covariates,
        )
        sections.extend(description.splitlines()[1:])
    context = "\n".join(sections)
    sample = {
        "domain": domain, "data_name": data_name, "attr": attr,
        "look_back": stop - start, "pred_window": horizon,
        "history": history.tolist(), "context_summary": context,
    }
    if input_context in {"full", "static"}:
        objective = f"Forecast {attr} for dataset {data_name} ({domain})."
    else:
        objective = "Forecast the target series."
    observed = data.iloc[start:stop][["date", attr] if input_context in {"full", "dynamic"} else [attr]]
    if input_context in {"dynamic", "none"}:
        observed = observed.rename(columns={attr: "target"})
    prompt = (
        f"{objective} The lookback has {stop - start} observations and the horizon is {horizon}.\n"
        f"Observed target history:\n{observed.to_string(index=False)}"
    )
    if context:
        prompt += "\n\nContext available at prediction time:\n" + context
    return sample, prompt, covariates, known_future


def run_progressive_sample(
    data_name, attr, look_back, pred_window, number, api_key,
    temperature=0.6, top_p=0.7, use_summary=True, _vision_analysis=True,
    *, domain, repo_root=None, model=None, memory=None,
    split=None, phase="test", data=None, artifact_root=None, require_timexer=False,
    top_k=3, fixed_retrieval=False, disabled_sources=(), retrieval_order="progressive",
    output_dir=None,
):
    """Run one forecast and save its evidence, prediction state and validation."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
    artifacts = Path(artifact_root) if artifact_root is not None else root
    if domain not in {"EPF", "ETTh"}:
        raise ValueError(f"Unsupported domain: {domain}")
    if look_back <= 0 or pred_window <= 0 or number < 0:
        raise ValueError("Lookback/horizon must be positive and sample number nonnegative")
    if data is None:
        data = pd.read_csv(root / "datasets" / f"{data_name}.csv")
        data.columns = data.columns.str.strip()
    if attr not in data or "date" not in data:
        raise ValueError(f"{data_name}.csv must contain date and {attr} columns")
    if split is None:
        if phase != "test":
            raise ValueError("A validation forecast requires an explicit split")
        cutoff = int(len(data) * 0.8)
        start, end = cutoff, len(data)
    else:
        cutoff = split.train_end
        start, end = split.bounds(phase)
    if cutoff < look_back + pred_window:
        raise ValueError("The training period must contain at least one complete forecasting window")
    stop = start + number * 24
    if stop + pred_window > end:
        raise IndexError(f"{phase} sample {number} has no complete prediction horizon")
    sample, prompt, covariates, known_future = forecast_inputs(
        data, stop - look_back, stop, pred_window, domain=domain, data_name=data_name, attr=attr,
    )
    base_forecast, forecaster = _load_base_forecast(
        artifacts, data_name, number, sample["history"], pred_window, phase=phase, required=require_timexer,
    )
    if memory is None:
        memory = prepare_memory(
            domain=domain, data_name=data_name, attr=attr, look_back=look_back,
            pred_window=pred_window, training_data=data.iloc[:cutoff].copy(),
            covariate_columns=covariates, known_future_covariates=known_future,
            api_key=api_key, repo_root=str(root), stride=24, artifact_root=artifacts,
            require_model_priors=require_timexer,
        )
    if model is None:
        from utils.api_ouput import deepseek_api_output
        model = deepseek_api_output(api_key=api_key, temperature=temperature, top_p=top_p)

    result = run_progressive_reasoning(
        model=model, base_forecast=base_forecast, base_prompt=prompt,
        memory=memory, sample=sample, top_k=top_k, fixed_retrieval=fixed_retrieval,
        disabled_sources=disabled_sources, retrieval_order=retrieval_order,
    )
    saved_number = len(range(0, cutoff - look_back - pred_window + 1, 24)) + number
    result.update({
        "index": 0, "method": "progressive", "temperature": temperature,
        "base_forecaster": forecaster, "sample_number": number,
        "saved_number": saved_number, "train_cutoff": cutoff, "origin": stop,
        "phase": phase, "test_start": split.test_start if split else cutoff,
        "known_future_covariates": known_future,
    })
    output_dir = (Path(output_dir) if output_dir is not None
                  else root / "results" / domain / "result_uq" / data_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"result_{attr}_{data_name}_{look_back}_{pred_window}_{saved_number}.json"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_dir, delete=False) as handle:
            temporary = handle.name
            json.dump([result], handle, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(temporary, output_file)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
    print(f"Saved progressive trajectory to {output_file}")
    return result
