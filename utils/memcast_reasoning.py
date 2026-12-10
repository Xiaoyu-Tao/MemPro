"""MemCast inference with composite retrieval and delayed MA feedback."""

from __future__ import annotations

from collections import deque
import json

import numpy as np

from utils.progressive_memory import extract_features
from utils.progressive_reasoning import _forecast, parse_belief, verify_forecast


def composite_similarities(history, candidates, *, weight, gamma):
    """Compute feature cosine and raw-space DTW for one or more candidate windows."""
    candidates = np.asarray(candidates, dtype=float)
    features = extract_features(history)
    others = np.stack([extract_features(candidate) for candidate in candidates])
    denominators = np.linalg.norm(features) * np.linalg.norm(others, axis=1)
    cosine = np.divide(others @ features, denominators, out=np.zeros(len(others)), where=denominators > 0)

    # Every cell on an antidiagonal depends on the previous two diagonals.
    height, width = len(history), candidates.shape[1]
    older = np.full((len(candidates), height + 1), np.inf)
    previous = older.copy()
    previous[:, 0] = 0
    history = np.asarray(history)
    for diagonal in range(1, height + width + 1):
        row = np.arange(max(1, diagonal - width), min(height, diagonal - 1) + 1)
        column = diagonal - row
        current = np.full_like(previous, np.inf)
        current[:, row] = np.abs(history[row - 1] - candidates[:, column - 1]) + np.minimum(
            np.minimum(previous[:, row], previous[:, row - 1]), older[:, row - 1],
        )
        older, previous = previous, current
    return weight * cosine + (1 - weight) * np.exp(-previous[:, height] / gamma)


class ConfidenceFeedback:
    """Apply a forecast's feedback only at origins after its target matures."""

    def __init__(self):
        self.scores = {}
        self.pending = deque()

    def add(self, origin, forecast, history, entry_ids, window):
        baseline = float(np.mean(history[-window:]))
        self.pending.append((origin, np.asarray(forecast), baseline, set(entry_ids)))

    def observe_until(self, origin, observed_targets):
        while self.pending and self.pending[0][0] + len(self.pending[0][1]) <= origin:
            start, forecast, baseline, entry_ids = self.pending.popleft()
            target = np.asarray(observed_targets[start:start + len(forecast)], dtype=float)
            if np.isfinite(target).all() and np.mean((forecast - target) ** 2) < np.mean((baseline - target) ** 2):
                for entry_id in entry_ids:
                    self.scores[entry_id] = self.scores.get(entry_id, 0.0) + 0.01


def _top(entries, similarities, feedback, k):
    ranked = []
    for entry in entries:
        similarity = similarities.get(entry["index"])
        if similarity is None:
            continue
        confidence = float(entry.get("confidence", 0)) + feedback.get(entry["id"], 0.0)
        ranked.append(dict(entry, similarity=similarity, confidence=confidence,
                           retrieval_score=similarity + confidence))
    return sorted(ranked, key=lambda entry: entry["retrieval_score"], reverse=True)[:k]


def _predict(model, prompt, horizon):
    _, response = model(
        prompt + f"\nReturn a JSON object with an array forecast of exactly {horizon} finite values, "
        "a string adjustment explaining the prediction, a string context_summary, and a concerns list."
    )
    return parse_belief(response, horizon)


def run_memcast(
    *, model, prompt, sample, memory, feedback, top_k=3, trajectories=4,
    similarity_weight=0.5, dtw_gamma=1.0, disabled_sources=(), aggregation="wisdom",
):
    """Generate independent trajectories, select one using wisdom, and reflect."""
    horizon = sample["pred_window"]
    available = set(memory.banks) - set(disabled_sources)
    similarities = dict(zip(
        memory.arrays["training_indices"],
        composite_similarities(
            sample["history"], memory.arrays["training_histories"],
            weight=similarity_weight, gamma=dtw_gamma,
        ),
    ))
    patterns = _top(memory.banks["pattern"], similarities, feedback, top_k) if "pattern" in available else []
    wisdom = []
    if "wisdom" in available and aggregation == "wisdom" and trajectories > 1:
        wisdom = _top(memory.banks["wisdom"], similarities, feedback, top_k)
    forecast_prompt = prompt + "\nHistorical analogies:\n" + json.dumps(patterns, ensure_ascii=False)
    count = 1 if aggregation == "single" else trajectories
    candidates = [_predict(model, forecast_prompt, horizon) for _ in range(count)]
    selected = 0
    if aggregation == "mean":
        chosen = dict(candidates[0], forecast=np.mean([x["forecast"] for x in candidates], axis=0).tolist())
    elif count > 1:
        _, answer = model(
            "Select the candidate consistent with successful historical strategies and avoid known failures. "
            "Return only the zero-based candidate index.\nWisdom:\n"
            + json.dumps(wisdom, ensure_ascii=False)
            + "\nCandidates:\n" + json.dumps(candidates, ensure_ascii=False)
        )
        selected = int(answer.strip())
        if not 0 <= selected < count:
            raise ValueError("Wisdom selector returned an out-of-range candidate index")
        chosen = candidates[selected]
    else:
        chosen = candidates[0]

    laws = memory.select_laws(sample, {}) if "law" in available else []
    violations = verify_forecast(chosen["forecast"], laws, sample)
    best = chosen
    best_violations = violations
    reflections = []
    for _ in range(3):
        if not violations:
            break
        correction = _predict(
            model, forecast_prompt
            + "\nApplicable laws:\n" + json.dumps(laws, ensure_ascii=False)
            + "\nRevise this candidate:\n" + json.dumps(chosen, ensure_ascii=False)
            + "\nViolations to fix:\n" + json.dumps(violations, ensure_ascii=False),
            horizon,
        )
        chosen = correction
        violations = verify_forecast(chosen["forecast"], laws, sample)
        reflections.append({"state": chosen, "violations": violations})
        if len(violations) < len(best_violations):
            best, best_violations = chosen, violations

    return {
        "method": "memcast",
        "candidates": candidates,
        "selected_candidate": selected,
        "patterns": patterns,
        "wisdom": wisdom,
        "laws": laws,
        "reflections": reflections,
        "verification": {"passed": not best_violations, "violations": best_violations},
        "parsed_prediction": _forecast(best["forecast"], horizon),
        "used_entry_ids": [entry["id"] for entry in patterns + wisdom],
    }
