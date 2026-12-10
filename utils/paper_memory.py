"""Build hierarchical memory from complete training windows."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np
import pandas as pd

from utils.experiment_protocol import STRIDE
from utils.memcast_reasoning import _predict, composite_similarities
from utils.progressive_memory import _validate_law, extract_features
from utils.progressive_pipeline import forecast_inputs


def write_json(path, value):
    """Publish a single complete JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = stream.name
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def request_json(model, prompt):
    _, response = model(prompt)
    if not isinstance(response, str):
        raise ValueError("The memory model did not return JSON text")
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", response.strip(), re.DOTALL | re.IGNORECASE)
    return json.loads(fence[1] if fence else response)


def training_fingerprint(training):
    return hashlib.sha256(pd.util.hash_pandas_object(training, index=False).values.tobytes()).hexdigest()


def manifest_path(root, domain, dataset):
    return root / "Memory" / "paper_protocol" / domain / f"{dataset}.json"


def require_training_memory(root, domain, dataset, training):
    path = manifest_path(root, domain, dataset)
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if metadata["train_rows"] != len(training) or metadata["training_fingerprint"] != training_fingerprint(training):
        raise ValueError(f"Training data do not match the memory manifest: {path}")


def build_paper_memory(
    *, training, model, root, domain, dataset, attr, look_back, horizon,
    quantile=0.4, similarity_weight=0.5, dtw_gamma=1.0,
):
    """Summarize continuations, distill success/failure wisdom and induce laws."""
    if not 0 < quantile < 1 or not 0 <= similarity_weight <= 1 or dtw_gamma <= 0:
        raise ValueError("Invalid memory distillation settings")
    manifest = manifest_path(root, domain, dataset)
    if manifest.exists():
        raise FileExistsError(f"Choose a new artifact root to rebuild {manifest}")
    cases = []
    for index, start in enumerate(range(0, len(training) - look_back - horizon + 1, STRIDE)):
        origin = start + look_back
        target = training.iloc[origin:origin + horizon][attr].to_numpy(dtype=float)
        history = training.iloc[start:origin][attr].to_numpy(dtype=float)
        if not np.isfinite(target).all() or not np.isfinite(history).all():
            continue
        sample, prompt, _, _ = forecast_inputs(
            training, start, origin, horizon, domain=domain, data_name=dataset, attr=attr,
        )
        trajectory = _predict(model, prompt, horizon)
        error = float(np.mean((np.asarray(trajectory["forecast"]) - target) ** 2))
        cases.append((index, sample, trajectory, target.tolist(), error))
    if not cases:
        raise ValueError("No complete finite training windows for memory accumulation")
    threshold = float(np.quantile([case[-1] for case in cases], quantile))

    memory_dir = root / "Memory"
    entries = []
    retained = {"good_cases_distilled": [], "bad_cases_distilled": []}
    pattern_dir = memory_dir / "pattern" / domain / dataset
    summary_dir = memory_dir / "cases" / domain / "summary_outputs" / dataset
    for index, sample, trajectory, target, error in cases:
        group = "good_cases_distilled" if error < threshold else "bad_cases_distilled"
        artifact = request_json(
            model,
            "Summarize the observed continuation in data_pattern (trend, volatility, and peaks). "
            "Distill a reusable context-dependent strategy in wisdom. Use success_insight or "
            "preventative_rule and include when_to_use. Only return a JSON object with "
            "data_pattern (string) and wisdom (object). "
            f"Trajectory class: {group}.\n"
            + json.dumps({"sample": sample, "training_target": target, "trajectory": trajectory,
                          "mse": error, "threshold": threshold}, ensure_ascii=False),
        )
        if (not isinstance(artifact, dict)
                or not isinstance(artifact.get("data_pattern"), str)
                or not artifact["data_pattern"].strip()
                or not isinstance(artifact.get("wisdom"), dict)):
            raise ValueError(f"Malformed pattern or wisdom for training window {index}")
        write_json(pattern_dir / f"pattern_{attr}_{dataset}_{look_back}_{horizon}_{index}.json",
                   {"data_pattern": artifact["data_pattern"]})

        collection = retained[group]
        wisdom = artifact["wisdom"]
        if collection:
            scores = composite_similarities(
                sample["history"], [item[1] for item in collection],
                weight=similarity_weight, gamma=dtw_gamma,
            )
            match = int(np.argmax(scores))
            if scores[match] > 0.95:
                collection[match] = (index, sample["history"], wisdom)
                continue
            if scores[match] > 0.8:
                old_index, old_history, old_wisdom = collection[match]
                merged = request_json(
                    model,
                    "Merge matching forecasting wisdom, preserving the applicable context "
                    "and success guidance or failure warning. Return a JSON wisdom object.\n"
                    + json.dumps([old_wisdom, wisdom], ensure_ascii=False),
                )
                if not isinstance(merged, dict):
                    raise ValueError("Wisdom fusion must return a JSON object")
                collection[match] = (old_index, old_history, merged)
                continue
        collection.append((index, sample["history"], wisdom))

    for group, collection in retained.items():
        for index, _, wisdom in collection:
            summary_path = summary_dir / f"result_{attr}_{dataset}_{look_back}_{horizon}_{index}.json"
            write_json(summary_path, {group: [{"file_index": index, "distilled": [wisdom]}]})
            entries.append({
                "id": f"{dataset}:{attr}:{look_back}:{horizon}:{index}",
                "summary_file": str(summary_path.relative_to(root)),
                "confidence": 0,
            })

    representative = np.linspace(0, len(cases) - 1, min(32, len(cases)), dtype=int)
    histories = [
        {"features": extract_features(cases[i][1]["history"]).tolist(),
         "context": cases[i][1]["context_summary"]}
        for i in representative
    ]
    laws = request_json(
        model,
        f"Induce executable forecasting constraints for {dataset}/{attr} using these representative "
        "training context and feature summaries. Feature order is mean, standard deviation, min, max, "
        "median, trend slope, mean daily standard deviation, lag-one correlation, mean absolute change, "
        "and change standard deviation. Return a JSON array of laws. Each law specifies kind "
        "(range with min/max, max_abs_change with value, or boundary with value) and a brief text "
        "description in the original target units. Only include justified constraints.\n"
        + json.dumps(histories, ensure_ascii=False),
    )
    if not isinstance(laws, list) or not all(isinstance(law, dict) for law in laws):
        raise ValueError("Law induction must return a JSON array of law objects")
    for law in laws:
        _validate_law(law)

    write_json(memory_dir / "laws" / domain / f"{dataset}.json", {"laws": laws})
    write_json(memory_dir / "cases" / domain / "vector_db" / dataset / f"db_{attr}_{look_back}_{horizon}.json",
               {"entries": entries})
    report = {
        "train_rows": len(training), "training_fingerprint": training_fingerprint(training),
        "training_windows": len(cases), "wisdom_threshold": threshold,
        "similarity_weight": similarity_weight, "dtw_gamma": dtw_gamma,
        "wisdom_entries": len(entries), "domain_laws": len(laws),
    }
    write_json(manifest, report)
    return report
