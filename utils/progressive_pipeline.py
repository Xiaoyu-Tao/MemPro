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


def _load_base_forecast(root, data_name, number, history, horizon):
    folder = root / "SmallModelPred" / data_name
    pred_path, history_path = folder / "pred.npy", folder / "history.npy"
    if not pred_path.exists():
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


def run_progressive_sample(
    data_name, attr, look_back, pred_window, number, api_key,
    temperature=0.6, top_p=0.7, use_summary=True, _vision_analysis=True,
    *, domain, repo_root=None, model=None, memory=None,
):
    """Run B0 -> B1 -> B2 -> B3 -> checked/repaired B4, then save one candidate.

    ``use_summary`` and ``_vision_analysis`` remain accepted for entry compatibility.
    Wisdom always uses training summaries; the new numerical-state flow does not
    require precomputed test vision analyses or expose test target values.
    ``model`` and ``memory`` can be injected for offline verification.
    """
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
    if domain not in {"EPF", "ETTh"}:
        raise ValueError(f"Unsupported domain: {domain}")
    if look_back <= 0 or pred_window <= 0 or number < 0:
        raise ValueError("Lookback/horizon must be positive and sample number nonnegative")
    data = pd.read_csv(root / "datasets" / f"{data_name}.csv")
    data.columns = data.columns.str.strip()
    if attr not in data or "date" not in data:
        raise ValueError(f"{data_name}.csv must contain date and {attr} columns")
    cutoff = int(len(data) * 0.8)
    if cutoff < look_back + pred_window:
        raise ValueError("The training period must contain at least one complete forecasting window")
    start = cutoff - look_back + number * 24
    stop = start + look_back
    if stop + pred_window > len(data):
        raise IndexError(f"Test sample {number} has no complete prediction horizon")

    history = data.iloc[start:stop][attr].to_numpy(dtype=float)
    if not np.isfinite(history).all():
        raise ValueError("Current target history contains non-finite values")
    covariates = [column for column in data.select_dtypes(include="number").columns if column != attr]
    known_future = _known_future_columns(covariates)
    past_context = data.iloc[start:stop][["date"] + covariates].copy()
    future_context = data.iloc[stop:stop + pred_window][["date"] + known_future].copy()
    context = summarize_context(
        past_context, future_context, domain=domain, data_name=data_name,
        attr=attr, covariate_columns=covariates,
    )
    sample = {
        "domain": domain, "data_name": data_name, "attr": attr,
        "look_back": look_back, "pred_window": pred_window,
        "history": history.tolist(), "context_summary": context,
    }
    base_forecast, forecaster = _load_base_forecast(root, data_name, number, history, pred_window)
    if memory is None:
        memory = prepare_memory(
            domain=domain, data_name=data_name, attr=attr, look_back=look_back,
            pred_window=pred_window, training_data=data.iloc[:cutoff].copy(),
            covariate_columns=covariates, known_future_covariates=known_future,
            api_key=api_key, repo_root=str(root), stride=24,
        )
    if model is None:
        from utils.api_ouput import deepseek_api_output
        model = deepseek_api_output(api_key=api_key, temperature=temperature, top_p=top_p)

    prompt = (
        f"Forecast {attr} for dataset {data_name} ({domain}). "
        f"The lookback has {look_back} observations and the horizon is {pred_window}.\n"
        "Revise the numerical state using applicable training-derived evidence. "
        "Keep the previous forecast where evidence does not justify a change. "
        "A failed historical strategy is a warning, not a recommendation.\n"
        "Observed target history:\n"
        + data.iloc[start:stop][["date", attr]].to_string(index=False)
    )
    result = run_progressive_reasoning(
        model=model, base_forecast=base_forecast, base_prompt=prompt,
        memory=memory, sample=sample, top_k=3,
    )
    saved_number = len(range(0, cutoff - look_back - pred_window + 1, 24)) + number
    result.update({
        "index": 0, "method": "progressive", "temperature": temperature,
        "base_forecaster": forecaster, "sample_number": number,
        "saved_number": saved_number, "train_cutoff": cutoff,
        "known_future_covariates": known_future,
    })
    output_dir = root / "results" / domain / "result_uq" / data_name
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
