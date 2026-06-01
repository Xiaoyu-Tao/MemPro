import copy
import threading
import json
import os
import re
from contextlib import contextmanager
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

import main.ETTh.ETTh_main_few_shot_reasoning as base_mod


MAX_AUTONOMOUS_ROUNDS = 3
AUTONOMOUS_QUERY_TYPES = ("pattern", "wisdom", "failure", "law")
AUTONOMOUS_PATCH_LOCK = threading.RLock()


def _finite_array(values: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    return arr[np.isfinite(arr)]


def _slope(values: np.ndarray) -> float:
    if values.size < 2:
        return 0.0
    xs = np.arange(values.size, dtype=float)
    x_mean = float(np.mean(xs))
    y_mean = float(np.mean(values))
    denom = float(np.sum((xs - x_mean) ** 2))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum((xs - x_mean) * (values - y_mean)) / denom)


def _diagnose(values: np.ndarray) -> Dict[str, Any]:
    if values.size == 0:
        return {
            "trend": "unknown",
            "regime": "unknown",
            "volatility": "unknown",
            "mean": None,
            "std": None,
            "recent_mean": None,
            "flags": ["empty_history"],
        }

    diffs = np.diff(values) if values.size > 1 else np.asarray([], dtype=float)
    std = float(np.std(values)) if values.size > 1 else 0.0
    mean = float(np.mean(values))
    recent = values[-min(values.size, 24):]
    recent_mean = float(np.mean(recent))
    slope = _slope(values)
    flags: List[str] = []

    if std > 1e-8 and abs(recent_mean - mean) / std > 0.6:
        flags.append("regime_shift")
    if std > 1e-8 and abs(float(values[-1]) - mean) / std > 2.5:
        flags.append("last_point_extreme")
    if diffs.size > 1 and np.std(diffs) > 0.8 * max(std, 1e-8):
        flags.append("high_volatility")

    if slope > 0.02 * max(std, 1e-8):
        trend = "up"
    elif slope < -0.02 * max(std, 1e-8):
        trend = "down"
    else:
        trend = "flat"

    if std > 1e-8 and recent_mean > mean + 0.6 * std:
        regime = "recent_high_regime"
    elif std > 1e-8 and recent_mean < mean - 0.6 * std:
        regime = "recent_low_regime"
    else:
        regime = "stable_regime"

    volatility = "high" if "high_volatility" in flags else "normal"
    return {
        "trend": trend,
        "regime": regime,
        "volatility": volatility,
        "mean": round(mean, 6),
        "std": round(std, 6),
        "recent_mean": round(recent_mean, 6),
        "flags": flags,
    }


def _needs_failure_query(diagnostics: Dict[str, Any], verifier_feedback: Optional[str]) -> bool:
    if verifier_feedback:
        return True
    flags = set(diagnostics.get("flags") or [])
    risky_flags = {"high_volatility", "last_point_extreme", "regime_shift"}
    if flags & risky_flags:
        return True
    if diagnostics.get("regime") in {"recent_high_regime", "recent_low_regime"}:
        return True
    return False


def _seed_query_types(diagnostics: Dict[str, Any], verifier_feedback: Optional[str]) -> List[str]:
    seed = ["pattern", "wisdom"]
    if _needs_failure_query(diagnostics, verifier_feedback):
        seed.append("failure")
    seed.append("law")
    return seed


def _load_json(path: Any) -> Any:
    if not path or not isinstance(path, str) or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _load_pattern(domain: str, data_name: str, attr: str, look_back: int, pred_window: int, idx: Any) -> str:
    if idx is None:
        return ""
    path = os.path.join(
        "Memory",
        "pattern",
        domain,
        data_name,
        f"pattern_{attr}_{data_name}_{look_back}_{pred_window}_{idx}.json",
    )
    payload = _load_json(path)
    if isinstance(payload, dict):
        value = payload.get("data_pattern", "")
        if isinstance(value, str):
            return value.strip()
    return ""


def _distilled_item_text(item: Any, query_type: str) -> str:
    if not isinstance(item, dict):
        return ""
    if query_type == "failure":
        fields = ["when_to_use", "failure_analysis", "preventative_rule", "meta_logic"]
    else:
        fields = ["when_to_use", "experience", "success_insight", "meta_logic"]
    parts: List[str] = []
    for field in fields:
        value = item.get(field)
        if value in (None, ""):
            continue
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)
        parts.append(f"{field}: {value}")
    return " | ".join(parts).strip()


def _case_distilled_text(case: Any, query_type: str, idx: Any) -> List[str]:
    if not isinstance(case, dict):
        return []
    out: List[str] = []
    pattern = case.get("data_pattern")
    distilled = case.get("distilled")
    if isinstance(pattern, str) and pattern.strip():
        out.append(f"data pattern from case {idx}: {pattern.strip()}")
    if isinstance(distilled, dict):
        distilled = [distilled]
    if isinstance(distilled, list):
        for item in distilled:
            text = _distilled_item_text(item, query_type)
            if text:
                out.append(f"{query_type} from case {idx}: {text}")
    return out


def _summary_to_evidence(summary: Dict[str, Any], query_type: str, idx: Any) -> List[str]:
    out: List[str] = []
    if query_type == "pattern":
        for key in ("common_data_patterns", "key_insights"):
            value = summary.get(key)
            if value is None:
                continue
            if isinstance(value, list):
                out.extend([f"{key} from case {idx}: {item}" for item in value if str(item).strip()])
            elif isinstance(value, dict):
                out.append(f"{key} from case {idx}: {json.dumps(value, ensure_ascii=False)}")
            else:
                text = str(value).strip()
                if text:
                    out.append(f"{key} from case {idx}: {text}")

    if query_type in {"wisdom", "failure"}:
        refined = summary.get("refined_distilled")
        if isinstance(refined, list):
            for item in refined:
                text = _distilled_item_text(item, query_type)
                if text:
                    out.append(f"{query_type} from case {idx}: {text}")

    if query_type == "wisdom":
        for case in summary.get("good_cases_distilled") or []:
            out.extend(_case_distilled_text(case, "wisdom", idx))

    if query_type == "failure":
        for case in summary.get("bad_cases_distilled") or []:
            out.extend(_case_distilled_text(case, "failure", idx))

    return out


def _law_evidence(values: np.ndarray, verifier_feedback: Optional[str]) -> List[str]:
    if values.size == 0:
        return ["Ensure the forecast has the requested length and finite numeric values."]
    hist_min = float(np.min(values))
    hist_max = float(np.max(values))
    hist_mean = float(np.mean(values))
    hist_std = float(np.std(values)) if values.size > 1 else 0.0
    lower = hist_mean - 3.0 * max(hist_std, 1e-6)
    upper = hist_mean + 3.0 * max(hist_std, 1e-6)
    laws = [
        f"Keep values near the historical support unless evidence justifies a shift: observed min={hist_min:.4f}, max={hist_max:.4f}, 3-sigma range=[{lower:.4f}, {upper:.4f}].",
        "Avoid abrupt boundary jumps from the last observed value unless future covariates clearly support them.",
        "Keep forecast volatility comparable to historical change volatility.",
    ]
    if hist_min >= 0:
        laws.append("Preserve non-negativity because the observed history is non-negative.")
    if verifier_feedback:
        laws.append(f"Correct the verifier issue directly: {verifier_feedback}")
    return laws


def _dedup(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        text = " ".join(str(item).split())
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def _compact_retrieved_examples(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    compact: List[Dict[str, Any]] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        example = item.get("example", item)
        example_index = None
        summary_file = None
        if isinstance(example, dict):
            example_index = example.get("index")
            summary_file = example.get("summary_file")
        compact_item = {
            "index": item.get("index", example_index),
            "similarity": item.get("similarity"),
            "confidence": item.get("confidence"),
            "combined_score": item.get("combined_score"),
            "example": {
                "index": example_index,
                "summary_file": summary_file,
            },
        }
        compact.append(compact_item)
    return compact


def _autonomous_retrieve_evidence(
    domain: str,
    data_name: str,
    attr: str,
    look_back: int,
    pred_window: int,
    query_type: str,
    examples: List[Dict[str, Any]],
    current_values: Iterable[float],
    verifier_feedback: Optional[str] = None,
    top_k: int = 3,
) -> List[str]:
    values = _finite_array(current_values)
    if query_type == "law":
        return _dedup(_law_evidence(values, verifier_feedback))[:top_k]

    evidence: List[str] = []
    for item in examples[: max(top_k * 2, top_k)]:
        ex = item.get("example", item) if isinstance(item, dict) else {}
        if not isinstance(ex, dict):
            continue
        idx = ex.get("index")
        summary = _load_json(ex.get("summary_file"))
        pattern = _load_pattern(domain, data_name, attr, look_back, pred_window, idx)

        if query_type == "pattern" and pattern:
            evidence.append(f"pattern from case {idx}: {pattern}")

        if isinstance(summary, dict):
            evidence.extend(_summary_to_evidence(summary, query_type, idx))

        if len(evidence) >= top_k:
            break
    return _dedup(evidence)[:top_k]


def _summarize_rounds(rounds: List[Dict[str, Any]]) -> str:
    if not rounds:
        return ""
    lines = ["### Previously completed autonomous rounds"]
    for item in rounds:
        lines.append(
            f"Round {item.get('round')} [{item.get('query_type')} / finalize={int(bool(item.get('finalize', False)))}]:"
        )
        planner = str(item.get("planner_decision") or "").strip()
        if planner:
            lines.append(f"Planner: {planner}")
        reasoning = str(item.get("reasoning") or "").strip()
        if reasoning:
            lines.append(f"Reasoning: {reasoning}")
    return "\n".join(lines)


def _parse_planner_decision(text: str, available_types: List[str]) -> Dict[str, Any]:
    raw = str(text or "")
    query_type = None
    finalize = False
    reason = ""

    m = re.search(r"<next_query>\s*([^<\n]+?)\s*</next_query>", raw, re.IGNORECASE)
    if m:
        candidate = m.group(1).strip().lower()
        if candidate in {"pattern", "wisdom", "failure", "law", "final"}:
            query_type = candidate

    m = re.search(r"<finalize>\s*([01]|true|false)\s*</finalize>", raw, re.IGNORECASE)
    if m:
        finalize = m.group(1).strip().lower() in {"1", "true"}
    if query_type == "final":
        finalize = True

    m = re.search(r"<reason>\s*([\s\S]*?)</reason>", raw, re.IGNORECASE)
    if m:
        reason = m.group(1).strip()

    if query_type not in available_types:
        query_type = ""
    return {
        "query_type": query_type,
        "finalize": finalize,
        "reason": reason,
        "raw": raw,
    }


def _call_model_once(model, prompt, context):
    try:
        return model(prompt)
    except Exception as e:
        if base_mod._is_auth_error(e):
            raise RuntimeError(
                f"API authentication failed during {context}. Check OPENAI_API_KEY and OPENAI_BASE_URL."
            ) from e
        print(f"Error during {context}: {e}")
        return "Error", "Error"


def _fallback_prediction_from_history(current_values, pred_window):
    values = _finite_array(current_values)
    if pred_window <= 0:
        return []
    if values.size == 0:
        return [0.0] * pred_window
    if values.size == 1:
        last = float(values[-1])
        return [last] * pred_window

    tail_len = min(values.size, max(8, min(pred_window, 24)))
    tail = values[-tail_len:]
    xs = np.arange(tail.size, dtype=float)
    try:
        coef = np.polyfit(xs, tail, 1)
        slope = float(coef[0])
        intercept = float(coef[1])
        preds = [float(slope * (tail.size + i) + intercept) for i in range(pred_window)]
        if not all(np.isfinite(preds)):
            raise ValueError('non-finite fallback forecast')
        return preds
    except Exception:
        last = float(tail[-1])
        return [last] * pred_window


def _format_numeric_answer_block(values):
    lines = ["<answer>", "```"]
    for v in values:
        try:
            num = float(v)
        except Exception:
            num = 0.0
        if not np.isfinite(num):
            num = 0.0
        lines.append(f"{num:.6f}")
    lines.extend(["```", "</answer>"])
    return "\n".join(lines)


def _build_final_answer_retry_prompt(round_prompt: str, pred_window: int, feedback: str) -> str:
    parts: List[str] = [round_prompt.rstrip()]
    reflection_block = ""
    if feedback:
        try:
            reflection_block = base_mod._build_reflection_block(feedback)
        except Exception:
            reflection_block = ""
    if reflection_block.strip():
        parts.append(reflection_block.rstrip())
    parts.append(
        "The previous response was incomplete.\n"
        f"Please rewrite it from scratch and output only a complete final <answer> block with exactly {pred_window} numeric forecast values.\n"
        "Do not add any explanation outside the <answer> block."
    )
    return "\n\n".join(part for part in parts if part).strip() + "\n"


def _normalize_prediction(pred_values, current_values, pred_window):
    clean = []
    for v in pred_values or []:
        try:
            num = float(v)
        except Exception:
            continue
        if np.isfinite(num):
            clean.append(num)
    if len(clean) >= pred_window:
        return clean[:pred_window], None
    if len(clean) > 0:
        padded = clean + [clean[-1]] * (pred_window - len(clean))
        return padded, 'padded_partial_prediction'
    return _fallback_prediction_from_history(current_values, pred_window), 'history_baseline_fallback'


def _fallback_query_type(
    diagnostics: Dict[str, Any],
    used_query_types: List[str],
    available_types: List[str],
) -> str:
    flags = set(diagnostics.get("flags") or [])
    if "pattern" in available_types and "pattern" not in used_query_types:
        return "pattern"
    if flags & {"high_volatility", "last_point_extreme", "regime_shift"} and "failure" in available_types:
        return "failure"
    if diagnostics.get("regime") in {"recent_high_regime", "recent_low_regime"} and "failure" in available_types:
        return "failure"
    for candidate in ("wisdom", "law", "failure", "pattern"):
        if candidate in available_types:
            return candidate
    return available_types[0] if available_types else "law"


def _build_planner_prompt(
    base_prompt: str,
    diagnostics: Dict[str, Any],
    completed_rounds: List[Dict[str, Any]],
    used_query_types: List[str],
    round_idx: int,
    max_rounds: int,
) -> str:
    previous_text = _summarize_rounds(completed_rounds)
    remaining = [q for q in AUTONOMOUS_QUERY_TYPES if q not in used_query_types or q == "law"]
    if not remaining:
        remaining = list(AUTONOMOUS_QUERY_TYPES)
    prompt = [
        base_prompt.rstrip(),
        "",
        "### Autonomous Retrieval Planner",
        f"You are choosing the next evidence type for round {round_idx} of {max_rounds}.",
        "Do not forecast yet. Decide which evidence would most improve the next reasoning step.",
        f"Available query types: {', '.join(remaining)}.",
        f"Current diagnostics: {json.dumps(diagnostics, ensure_ascii=False)}",
    ]
    if previous_text:
        prompt.extend(["", previous_text])
    prompt.extend(
        [
            "",
            "Return exactly in this format:",
            "<next_query>pattern|wisdom|failure|law|final</next_query>",
            "<finalize>0 or 1</finalize>",
            "<reason>brief reason</reason>",
        ]
    )
    return "\n".join(prompt)


def _build_autonomous_round_prompt(
    base_prompt: str,
    round_idx: int,
    query_type: str,
    retrieved_evidence: List[str],
    previous_rounds: List[Dict[str, Any]],
    pred_window: int,
    final_round: bool = False,
) -> str:
    previous_text = ""
    if previous_rounds:
        previous_text = "\n\n### Previous Autonomous Rounds\n"
        for item in previous_rounds:
            previous_text += (
                f"Round {item['round']} ({item['query_type']}):\n"
                f"{item.get('reasoning', '')}\n\n"
            )

    evidence_lines = [
        f"Stage: autonomous_retrieval_round_{round_idx}",
        f"Query type: {query_type}",
        "Retrieved evidence:",
    ]
    for idx, item in enumerate(retrieved_evidence, start=1):
        evidence_lines.append(f"{idx}. {item}")
    evidence_block = "\n".join(evidence_lines)

    if final_round:
        instruction = f"""
### Autonomous Reasoning Round {round_idx}
Use the retrieved evidence and prior reasoning to produce the final forecast.
First write a concise reasoning update for this round. Then output the final forecast.
The final <answer> block must contain exactly {pred_window} numeric forecast values.
Do not output fewer or more than {pred_window} values.
"""
    else:
        instruction = f"""
### Autonomous Reasoning Round {round_idx}
Use the retrieved evidence to update the intermediate reasoning only.
Do not output the final <answer> block in this round.
Return a concise intermediate reasoning note only.
"""

    return (
        base_prompt
        + previous_text
        + "\n\n### Retrieved Evidence For This Round\n"
        + evidence_block
        + "\n"
        + instruction
    )


def _run_autonomous_reasoning_rounds(model, base_prompt, evidence_payload, pred_window):
    diagnostics = evidence_payload.get("diagnostics") or {}
    current_values = evidence_payload.get("current_values") or []
    retrieved_examples = evidence_payload.get("retrieved_examples") or []
    verifier_feedback = evidence_payload.get("verifier_feedback")
    max_rounds = int(evidence_payload.get("max_rounds") or MAX_AUTONOMOUS_ROUNDS)
    completed_rounds: List[Dict[str, Any]] = []
    used_query_types: List[str] = []
    final_reasoning = "Error"
    final_answer = "Error"

    for round_idx in range(1, max_rounds + 1):
        available_types = [q for q in AUTONOMOUS_QUERY_TYPES if q not in used_query_types or q == "law"]
        if not available_types:
            available_types = list(AUTONOMOUS_QUERY_TYPES)

        planner_prompt = _build_planner_prompt(
            base_prompt=base_prompt,
            diagnostics=diagnostics,
            completed_rounds=completed_rounds,
            used_query_types=used_query_types,
            round_idx=round_idx,
            max_rounds=max_rounds,
        )
        planner_reasoning, planner_response = _call_model_once(
            model,
            planner_prompt,
            context=f"autonomous planner round {round_idx}",
        )
        decision = _parse_planner_decision(planner_response, available_types)
        query_type = decision.get("query_type") or ""
        if not query_type:
            query_type = _fallback_query_type(diagnostics, used_query_types, list(available_types))
        finalize_requested = bool(decision.get("finalize")) or round_idx == max_rounds

        if query_type == "final":
            query_type = _fallback_query_type(diagnostics, used_query_types, list(available_types))
            finalize_requested = True

        retrieved_evidence = _autonomous_retrieve_evidence(
            domain="ETTh",
            data_name=evidence_payload.get("data_name", ""),
            attr=evidence_payload.get("attr", ""),
            look_back=int(evidence_payload.get("look_back") or 0),
            pred_window=int(evidence_payload.get("pred_window") or pred_window),
            query_type=query_type,
            examples=retrieved_examples,
            current_values=current_values,
            verifier_feedback=verifier_feedback,
            top_k=3,
        )
        if not retrieved_evidence:
            retrieved_evidence = ["No specific memory item found; rely on conservative time-series constraints."]

        round_prompt = _build_autonomous_round_prompt(
            base_prompt=base_prompt,
            round_idx=round_idx,
            query_type=query_type,
            retrieved_evidence=retrieved_evidence,
            previous_rounds=completed_rounds,
            pred_window=pred_window,
            final_round=finalize_requested,
        )
        if finalize_requested:
            reasoning, response = base_mod._call_model_with_retries(
                model,
                round_prompt,
                context=f"autonomous final round {round_idx} ({query_type})",
            )
        else:
            reasoning, response = _call_model_once(
                model,
                round_prompt,
                context=f"autonomous round {round_idx} ({query_type})",
            )

        round_pred_values = base_mod.get_result(response)
        round_retry_reason = None
        round_fallback_reason = None
        if finalize_requested:
            reasoning_text = base_mod._round_reasoning_text(reasoning, response)
            if len(round_pred_values) < pred_window:
                retry_feedback = (
                    f"Final answer incomplete: extracted {len(round_pred_values)}/{pred_window} numeric forecast values."
                )
                retry_prompt = _build_final_answer_retry_prompt(round_prompt, pred_window, retry_feedback)
                retry_reasoning, retry_response = base_mod._call_model_with_retries(
                    model,
                    retry_prompt,
                    context=f"autonomous final retry round {round_idx} ({query_type})",
                )
                retry_pred_values = base_mod.get_result(retry_response)
                retry_reasoning_text = base_mod._round_reasoning_text(retry_reasoning, retry_response)
                if len(retry_pred_values) >= pred_window:
                    response = retry_response
                    round_pred_values = retry_pred_values
                    reasoning_text = retry_reasoning_text
                else:
                    round_retry_reason = (
                        f"{retry_feedback} Retry still incomplete: {len(retry_pred_values)}/{pred_window}."
                    )
                    normalized_pred_values, round_fallback_reason = _normalize_prediction(
                        retry_pred_values,
                        current_values,
                        pred_window,
                    )
                    response = _format_numeric_answer_block(normalized_pred_values)
                    fallback_note = f"Fallback applied: {round_fallback_reason}"
                    if retry_reasoning_text and retry_reasoning_text != "Error":
                        reasoning_text = retry_reasoning_text + "\n\n" + f"Retry attempted: {round_retry_reason}"
                        reasoning_text = reasoning_text + "\n\n" + fallback_note
                    else:
                        reasoning_text = f"Retry attempted: {round_retry_reason}\n\n{fallback_note}"
        else:
            reasoning_text = base_mod._round_reasoning_text(reasoning, response)

        round_record = {
            "round": round_idx,
            "query_type": query_type,
            "finalize": finalize_requested,
            "planner_reasoning": planner_reasoning,
            "planner_response": planner_response,
            "planner_decision": decision,
            "retrieved_evidence": retrieved_evidence,
            "fallback_reason": round_fallback_reason,
            "retry_reason": round_retry_reason,
            "reasoning": reasoning_text,
            "model_reasoning": reasoning,
            "model_response": response,
        }
        completed_rounds.append(round_record)
        used_query_types.append(query_type)

        if finalize_requested:
            final_reasoning = reasoning_text
            final_answer = response
            break

    combined_reasoning = "\n\n".join(
        f"Round {item['round']} - {item['query_type']}:\n{item.get('reasoning', '')}"
        for item in completed_rounds
    )
    return combined_reasoning or final_reasoning, final_answer, completed_rounds


@contextmanager
def _patched_reasoning_hooks():
    original_build = base_mod.build_agentic_evidence_payload
    original_run = base_mod._run_agentic_reasoning_rounds
    try:
        base_mod.build_agentic_evidence_payload = _autonomous_build_agentic_evidence_payload
        base_mod._run_agentic_reasoning_rounds = _run_autonomous_reasoning_rounds
        yield
    finally:
        base_mod.build_agentic_evidence_payload = original_build
        base_mod._run_agentic_reasoning_rounds = original_run


def _autonomous_build_agentic_evidence_payload(
    domain: str,
    data_name: str,
    attr: str,
    look_back: int,
    pred_window: int,
    current_values: Iterable[float],
    retrieved_examples: List[Dict[str, Any]],
    verifier_feedback: Optional[str] = None,
    top_k: int = 3,
) -> Dict[str, Any]:
    values = _finite_array(current_values)
    diagnostics = _diagnose(values)
    seed_query_types = _seed_query_types(diagnostics, verifier_feedback)
    block_lines = [
        "",
        "### Autonomous Retrieval Controller",
        "This version does not follow a fixed three-step retrieval schedule.",
        f"Maximum autonomous rounds: {MAX_AUTONOMOUS_ROUNDS}.",
        "At each round, the model may choose the next evidence type on demand.",
        f"Available query types: {', '.join(AUTONOMOUS_QUERY_TYPES)}.",
        f"Seed query preference: {', '.join(seed_query_types)}.",
        f"Current diagnostics: {json.dumps(diagnostics, ensure_ascii=False)}",
        "Use the retrieved evidence to update the hypothesis before giving the final forecast.",
    ]
    if verifier_feedback:
        block_lines.append(f"Verifier feedback from the previous attempt: {verifier_feedback}")

    return {
        "block": "\n".join(block_lines) + "\n",
        "diagnostics": diagnostics,
        "seed_query_types": seed_query_types,
        "retrieved_examples": _compact_retrieved_examples(retrieved_examples),
        "verifier_feedback": verifier_feedback,
        "current_values": list(values.tolist()) if values.size else [],
        "data_name": data_name,
        "attr": attr,
        "look_back": look_back,
        "pred_window": pred_window,
        "top_k": top_k,
        "max_rounds": MAX_AUTONOMOUS_ROUNDS,
    }


def ETTh_main_few_shot_reasoning(
    data_name,
    attr,
    look_back,
    pred_window,
    number,
    api_key,
    temperature=0.6,
    top_p=0.7,
    num_similar_examples=10,
    num_few_shot_examples=3,
    use_summary=False,
    _vision_analysis=True,
    _covariate_data=True,
):
    with AUTONOMOUS_PATCH_LOCK:
        with _patched_reasoning_hooks():
            return base_mod.ETTh_main_few_shot_reasoning(
            data_name,
            attr,
            look_back,
            pred_window,
            number,
            api_key,
            temperature=temperature,
            top_p=top_p,
            num_similar_examples=num_similar_examples,
            num_few_shot_examples=num_few_shot_examples,
            use_summary=use_summary,
            _vision_analysis=_vision_analysis,
            _covariate_data=_covariate_data,
        )

