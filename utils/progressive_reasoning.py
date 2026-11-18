"""Three structured belief updates followed by an executable law check.

Retrieval queries use the current state directly; there is no separate query-
generation model call. Memory contents are read-only during this workflow.
"""

import copy
import json
import math
import numbers
import re
from typing import Any, Dict, List


PIPELINE_VERSION = "progressive_v1"


def _forecast(values, horizon):
    if not isinstance(values, (list, tuple)) or len(values) != horizon:
        raise ValueError(f"forecast must contain exactly {horizon} numeric values")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise ValueError("forecast values must be numbers, not strings or booleans")
        try:
            numeric = float(value)
        except (OverflowError, ValueError):
            raise ValueError("forecast values must be finite") from None
        if not math.isfinite(numeric):
            raise ValueError("forecast values must be finite")
        result.append(numeric)
    return result


def parse_belief(response, horizon):
    """Accept one JSON object (optionally fenced), never numbers from prose."""
    if not isinstance(response, str):
        raise ValueError("belief response must be JSON text")
    text = response.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    try:
        payload = json.loads(text)
    except (ValueError, TypeError):
        raise ValueError("belief response is not a JSON object") from None
    if not isinstance(payload, dict):
        raise ValueError("belief response must be a JSON object")
    for key in ("adjustment", "context_summary"):
        if not isinstance(payload.get(key), str):
            raise ValueError(f"{key} must be a string")
    concerns = payload.get("concerns")
    if not isinstance(concerns, list) or any(not isinstance(item, str) for item in concerns):
        raise ValueError("concerns must be a list of strings")
    return {
        "forecast": _forecast(payload.get("forecast"), horizon),
        "adjustment": payload["adjustment"],
        "context_summary": payload["context_summary"],
        "concerns": list(concerns),
    }


def _scope(sample):
    return (
        f"Domain: {sample['domain']}; dataset: {sample['data_name']}; "
        f"target: {sample['attr']}; horizon: {sample['pred_window']}."
    )


def build_context_query(sample, state):
    return "\n".join([
        _scope(sample),
        "Static attributes and dynamic covariate conditions:",
        sample.get("context_summary", ""),
        "Current unresolved questions:",
        *state["concerns"],
    ])


def build_wisdom_query(sample, state):
    values = state["forecast"]
    description = (
        f"first={values[0]:.6g}, last={values[-1]:.6g}, "
        f"mean={sum(values) / len(values):.6g}, min={min(values):.6g}, "
        f"max={max(values):.6g}, end_to_start_change={values[-1] - values[0]:.6g}"
    )
    return "\n".join([
        _scope(sample),
        "Observed contextual conditions: " + sample.get("context_summary", ""),
        "Current contextual interpretation: " + state["context_summary"],
        "Current forecast: " + description,
        "Latest adjustment: " + state["adjustment"],
        "Unresolved questions:",
        *state["concerns"],
    ])


def _law_number(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        value = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f"{name} must be a finite number") from None
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def verify_forecast(forecast, laws, sample):
    """Return explicit violations. Optional numeric laws must be configured."""
    violations = []
    horizon = sample["pred_window"]
    # Structural checks cannot be disabled by an empty or partial law bank.
    try:
        values = _forecast(forecast, horizon)
    except ValueError as exc:
        return [{"id": "forecast_structure", "kind": "structure", "detail": str(exc)}]
    for law in laws:
        kind = law.get("kind")
        detail = None
        if kind == "length":
            if len(values) != int(law["value"]):
                detail = f"expected {law['value']} values, received {len(values)}"
        elif kind == "finite":
            continue  # Already checked above.
        elif kind == "range":
            low, high = law.get("min"), law.get("max")
            if low is None and high is None:
                raise ValueError("range law requires at least one finite bound")
            low = _law_number(low, "range minimum") if low is not None else None
            high = _law_number(high, "range maximum") if high is not None else None
            if low is not None and high is not None and low > high:
                raise ValueError("range minimum exceeds maximum")
            bad = [i for i, v in enumerate(values)
                   if (low is not None and v < low) or (high is not None and v > high)]
            if bad:
                detail = f"values outside [{low}, {high}] at indices {bad}"
        elif kind == "max_abs_change":
            limit = _law_number(law["value"], "max_abs_change limit")
            if limit < 0:
                raise ValueError("max_abs_change law requires a finite non-negative limit")
            bad = [i for i in range(1, len(values)) if abs(values[i] - values[i - 1]) > limit]
            if bad:
                detail = f"consecutive change exceeds {limit} at indices {bad}"
        elif kind == "boundary":
            limit = _law_number(law["value"], "boundary limit")
            if limit < 0 or not sample.get("history"):
                raise ValueError("boundary law requires history and a finite non-negative limit")
            change = abs(values[0] - _law_number(sample["history"][-1], "last history value"))
            if change > limit:
                detail = f"first-point change {change:.6g} exceeds boundary limit {limit}"
        else:
            raise ValueError(f"unsupported executable law kind: {kind!r}")
        if detail:
            violations.append({"id": law.get("id", kind), "kind": kind, "detail": detail})
    return violations


_INSTRUCTIONS = {
    "prior_pattern": (
        "Update the numerical baseline using retrieved historical prior anchors and pattern evidence. "
        "Compare their applicability and reliability; do not copy historical absolute levels blindly. "
        "Retain the base forecast wherever evidence does not justify a change."
    ),
    "context": (
        "Adjust the previous forecast using independently retrieved contextual cases and the current "
        "known covariate conditions. Change only the relevant periods; identify remaining uncertainties."
    ),
    "wisdom": (
        "Refine the current forecast using applicable positive experience and negative failure lessons. "
        "A failure case describes a mistake to avoid, not a strategy to copy. Preserve justified earlier changes."
    ),
    "law": "Repair only the explicitly reported law violations, preserving other justified forecast components.",
}


def _update(model, base_prompt, base_forecast, state, evidence, stage, horizon, violations=None):
    prompt = "\n\n".join([
        base_prompt,
        "Progressive forecast stage: " + stage,
        _INSTRUCTIONS[stage],
        "Original base forecast (immutable anchor):\n" + json.dumps(base_forecast),
        "Previous structured belief:\n" + json.dumps(state, ensure_ascii=False, allow_nan=False),
        "Newly retrieved evidence, including similarity and confidence:\n"
        + json.dumps(evidence, ensure_ascii=False, allow_nan=False),
        "A confidence_kind of feedback_counter is an uncalibrated historical feedback count; "
        "zero means no positive feedback recorded, not that the evidence is invalid. "
        "A relative_training_mae score describes prior forecast reliability on training cases.",
        "Violations to repair:\n" + json.dumps(violations or [], ensure_ascii=False),
        (
            "Return ONLY a JSON object with exactly these fields: "
            f'"forecast": an array of exactly {horizon} finite numbers; '
            '"adjustment": a concise description of affected periods, direction and evidence; '
            '"context_summary": a concise summary of known external conditions; '
            '"concerns": an array of unresolved questions (empty if none). '
            "Return the complete updated forecast, not a delta, prose, or an <answer> block. "
            "If evidence is missing or inapplicable, retain the previous forecast. "
            "These JSON instructions take precedence over any earlier output-format instructions."
        ),
    ])
    reasoning, response = model(prompt)
    error = None
    try:
        updated = parse_belief(response, horizon)
    except ValueError as exc:
        error = str(exc)
        updated = copy.deepcopy(state)
        updated["concerns"].append(f"Rejected invalid {stage} update: {error}; retained previous state.")
    return updated, reasoning, response, error


def run_progressive_reasoning(*, model, base_forecast, base_prompt, memory, sample, top_k=3):
    """Run one candidate trajectory with three model updates and at most one repair."""
    horizon = sample["pred_window"]
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise ValueError("pred_window must be a positive integer")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    history = list(sample.get("history", []))
    if not history:
        raise ValueError("history must not be empty")
    _forecast(history, len(history))
    base = _forecast(list(base_forecast), horizon)
    state = {
        "forecast": list(base),
        "adjustment": "Initialized from the base forecaster; no memory adjustment yet.",
        "context_summary": sample.get("context_summary", ""),
        "concerns": ["External conditions and prior forecasting lessons have not yet been checked."],
    }
    initial_state = copy.deepcopy(state)
    rounds: List[Dict[str, Any]] = []
    errors = []
    for round_idx, stage in enumerate(("prior_pattern", "context", "wisdom"), start=1):
        if stage == "prior_pattern":
            evidence = memory.search_prior(sample, top_k) + memory.search_pattern(sample, top_k)
            query = {"history": list(sample["history"]), "scope": _scope(sample)}
            tools = ["prior", "pattern"]
        elif stage == "context":
            query = build_context_query(sample, state)
            evidence = memory.search_context(query, top_k)
            tools = ["context"]
        else:
            query = build_wisdom_query(sample, state)
            evidence = memory.search_wisdom(query, top_k)
            tools = ["wisdom"]
        previous = copy.deepcopy(state)
        state, reasoning, response, error = _update(
            model, base_prompt, base, state, evidence, stage, horizon,
        )
        if error:
            errors.append({"stage": stage, "error": error})
        rounds.append({
            "round": round_idx, "stage": stage, "query_type": stage, "finalize": False,
            "memory_tools": tools, "retrieval_query": query, "retrieved_evidence": evidence,
            "input_state": previous, "output_state": copy.deepcopy(state),
            "reasoning": state["adjustment"], "model_reasoning": reasoning,
            "model_response": response, "update_error": error,
        })

    laws = list(memory.select_laws(sample, copy.deepcopy(state)))
    kinds = {law.get("kind") for law in laws}
    if "length" not in kinds:
        laws.append({"id": "length", "kind": "length", "value": horizon})
    if "finite" not in kinds:
        laws.append({"id": "finite", "kind": "finite"})
    violations_before = verify_forecast(state["forecast"], laws, sample)
    previous = copy.deepcopy(state)
    reasoning = response = error = None
    if violations_before:
        state, reasoning, response, error = _update(
            model, base_prompt, base, state, laws, "law", horizon, violations_before,
        )
        if error:
            errors.append({"stage": "law", "error": error})
    violations = verify_forecast(state["forecast"], laws, sample)
    verification = {
        "passed": not violations,
        "violations_before_repair": violations_before,
        "violations": violations,
        "repair_attempted": bool(violations_before),
        "repair_error": error,
    }
    rounds.append({
        "round": 4, "stage": "law", "query_type": "law", "finalize": True,
        "memory_tools": ["law"],
        "retrieval_query": {"scope": _scope(sample), "forecast": previous["forecast"]},
        "retrieved_evidence": laws, "input_state": previous, "output_state": copy.deepcopy(state),
        "reasoning": "Verified executable laws." if not violations_before else state["adjustment"],
        "model_reasoning": reasoning, "model_response": response, "update_error": error,
        "verification": verification,
    })
    return {
        "pipeline_version": PIPELINE_VERSION,
        "base_forecast": base,
        "initial_state": initial_state,
        "final_state": copy.deepcopy(state),
        "verification": verification,
        "update_errors": errors,
        "reasoning": "\n\n".join(f"{item['stage']}: {item['reasoning']}" for item in rounds),
        "answer": "<answer>" + ", ".join(format(v, ".15g") for v in state["forecast"]) + "</answer>",
        "parsed_prediction": list(state["forecast"]),
        "fixed_order_reasoning_rounds": rounds,
    }
