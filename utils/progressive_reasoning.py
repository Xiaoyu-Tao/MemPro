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


PIPELINE_VERSION = "progressive_v2"
STAGE_SOURCES = {
    "prior_pattern": ("prior", "pattern"),
    "context": ("context",),
    "wisdom": ("wisdom",),
    "law": ("law",),
}
SOURCE_NAMES = frozenset(source for sources in STAGE_SOURCES.values() for source in sources)
RETRIEVAL_ORDERS = {
    "progressive": ("prior_pattern", "context", "wisdom", "law"),
    "context-first": ("context", "prior_pattern", "wisdom", "law"),
    "wisdom-first": ("wisdom", "prior_pattern", "context", "law"),
    "reverse": ("law", "wisdom", "context", "prior_pattern"),
}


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


def _retrieve(memory, source, sample, questions, k, query):
    if hasattr(memory, "retrieve"):
        return memory.retrieve(source, sample, questions, k)
    # Keep support for older injected memory backends with one method per source.
    if source in {"pattern", "prior"}:
        return getattr(memory, f"search_{source}")(sample, k)
    if source == "law":
        return list(memory.select_laws(sample, {"concerns": list(questions)}))[:k]
    return getattr(memory, f"search_{source}")(query, k)


def run_progressive_reasoning(
    *, model, base_forecast, base_prompt, memory, sample, top_k=3,
    fixed_retrieval=False, disabled_sources=(), retrieval_order="progressive",
):
    """Update the prediction state once per stage with a fixed per-source budget."""
    horizon = sample["pred_window"]
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise ValueError("pred_window must be a positive integer")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if retrieval_order not in RETRIEVAL_ORDERS:
        raise ValueError(f"Unknown retrieval order: {retrieval_order}")
    disabled = set(disabled_sources)
    if disabled - SOURCE_NAMES:
        raise ValueError(f"Unknown evidence sources: {sorted(disabled - SOURCE_NAMES)}")
    history = list(sample.get("history", []))
    if not history:
        raise ValueError("history must not be empty")
    _forecast(history, len(history))
    base = _forecast(list(base_forecast), horizon)
    state = {
        "base_forecast": list(base),
        "forecast": list(base),
        "adjustment": "",
        "context_summary": sample.get("context_summary", ""),
        "concerns": [],
        "evidence": [],
        "retrieval_cues": [],
    }
    initial_state = copy.deepcopy(state)
    rounds: List[Dict[str, Any]] = []
    errors = []
    laws = []
    verification = {}
    for round_idx, stage in enumerate(RETRIEVAL_ORDERS[retrieval_order], start=1):
        questions = [] if fixed_retrieval else state["concerns"]
        query = {"scope": _scope(sample), "history": history, "questions": list(questions)}
        active_sources = [source for source in STAGE_SOURCES[stage] if source not in disabled]
        evidence = []
        for source in active_sources:
            legacy_query = query
            if not hasattr(memory, "retrieve") and source in {"context", "wisdom"}:
                legacy_state = dict(state, concerns=questions)
                builder = build_context_query if source == "context" else build_wisdom_query
                legacy_query = builder(sample, legacy_state)
                query["legacy_text"] = legacy_query
            evidence.extend(_retrieve(memory, source, sample, questions, top_k, legacy_query))

        previous = copy.deepcopy(state)
        reasoning = response = error = None
        if stage == "law":
            laws = evidence
            violations_before = verify_forecast(state["forecast"], laws, sample)
            if violations_before:
                state, reasoning, response, error = _update(
                    model, base_prompt, base, state, laws, stage, horizon, violations_before,
                )
            violations = verify_forecast(state["forecast"], laws, sample)
            verification = {
                "passed": not violations,
                "violations_before_repair": violations_before,
                "violations": violations,
                "repair_attempted": bool(violations_before),
                "repair_error": error,
            }
        else:
            state, reasoning, response, error = _update(
                model, base_prompt, base, state, evidence, stage, horizon,
            )
        if error:
            errors.append({"stage": stage, "error": error})
        state.update(
            base_forecast=list(base),
            evidence=evidence,
            retrieval_cues=[
                {key: entry[key] for key in (
                    "id", "similarity", "confidence", "base_score", "question_bonus", "retrieval_score",
                ) if key in entry}
                for entry in evidence
            ],
        )
        step = {
            "round": round_idx, "stage": stage, "query_type": stage,
            "finalize": round_idx == 4, "memory_tools": active_sources,
            "retrieval_query": query, "retrieved_evidence": evidence,
            "input_state": previous, "output_state": copy.deepcopy(state),
            "reasoning": (state["adjustment"] if stage != "law" or verification["repair_attempted"]
                          else "Verified forecast and applicable laws."),
            "model_reasoning": reasoning, "model_response": response, "update_error": error,
        }
        if stage == "law":
            step["verification"] = dict(verification)
        rounds.append(step)

    if RETRIEVAL_ORDERS[retrieval_order][-1] != "law":
        violations = verify_forecast(state["forecast"], laws, sample)
        verification.update(passed=not violations, violations=violations)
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
