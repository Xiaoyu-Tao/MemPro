import json
import math
import os
from typing import Any, Dict, Iterable, List, Optional

import numpy as np


def build_agentic_evidence_block(
    domain: str,
    data_name: str,
    attr: str,
    look_back: int,
    pred_window: int,
    current_values: Iterable[float],
    retrieved_examples: List[Dict[str, Any]],
    verifier_feedback: Optional[str] = None,
    top_k: int = 3,
) -> str:
    return build_agentic_evidence_payload(
        domain=domain,
        data_name=data_name,
        attr=attr,
        look_back=look_back,
        pred_window=pred_window,
        current_values=current_values,
        retrieved_examples=retrieved_examples,
        verifier_feedback=verifier_feedback,
        top_k=top_k,
    )["block"]


def build_agentic_evidence_payload(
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
    """Build a compact reasoning-time evidence block from existing MemCast memory.

    This is intentionally a thin inference-stage layer: it reuses the historical
    examples already retrieved by MemCast and their summary/pattern memory, then
    presents them as Search-o1-like intermediate evidence requests.
    """
    values = _finite_array(current_values)
    diagnostics = _diagnose(values)
    queries = _plan_queries(diagnostics, verifier_feedback)
    if not queries:
        return {
            "block": "",
            "diagnostics": diagnostics,
            "verifier_feedback": verifier_feedback,
            "steps": [],
        }

    lines = [
        "",
        "### Agentic Evidence-Interleaved Reasoning",
        "Use the following reasoning-time evidence requests before producing the final forecast.",
        "Each request was triggered by the current intermediate uncertainty and answered from existing MemCast memory.",
        "Do not copy historical futures directly; use the evidence to update your intermediate judgment.",
        "",
        f"Current diagnostics: {json.dumps(diagnostics, ensure_ascii=False)}",
    ]
    if verifier_feedback:
        lines.append(f"Verifier feedback from the previous attempt: {verifier_feedback}")

    trace_steps: List[Dict[str, Any]] = []
    for step, query in enumerate(queries, start=1):
        evidence = _retrieve_evidence(
            domain=domain,
            data_name=data_name,
            attr=attr,
            look_back=look_back,
            pred_window=pred_window,
            query_type=query["type"],
            examples=retrieved_examples,
            top_k=top_k,
        )
        if query["type"] == "law":
            evidence.extend(_law_evidence(values, verifier_feedback))
        if not evidence:
            evidence.append("No specific memory item found; rely on conservative time-series constraints.")
        refined_evidence = evidence[:top_k]
        trace_steps.append(
            {
                "step": step,
                "stage": query["stage"],
                "evidence_type": query["type"],
                "intermediate_uncertainty": query["uncertainty"],
                "evidence_query": query["question"],
                "refined_evidence": refined_evidence,
                "intermediate_judgment": query["judgment"],
            }
        )

        lines.extend(
            [
                "",
                f"Evidence step {step}: {query['stage']} -> {query['type']}",
                f"Intermediate uncertainty: {query['uncertainty']}",
                f"Evidence query: {query['question']}",
                "Refined evidence:",
            ]
        )
        for idx, item in enumerate(refined_evidence, start=1):
            lines.append(f"{idx}. {item}")
        lines.append(f"Intermediate judgment to apply: {query['judgment']}")

    lines.extend(
        [
            "",
            "Before the final <answer>, briefly follow this order:",
            "1. Diagnose the current pattern using pattern evidence.",
            "2. Form or update the forecast hypothesis using wisdom evidence.",
            "3. If failure evidence was retrieved, avoid the matched risky behavior.",
            "4. Verify range, smoothness, boundary, and length constraints before writing the numeric sequence.",
        ]
    )
    block = "\n".join(lines) + "\n"
    return {
        "block": block,
        "diagnostics": diagnostics,
        "verifier_feedback": verifier_feedback,
        "steps": trace_steps,
    }


def build_reflection_evidence_block(
    domain: str,
    data_name: str,
    attr: str,
    look_back: int,
    pred_window: int,
    current_values: Iterable[float],
    retrieved_examples: List[Dict[str, Any]],
    verifier_feedback: str,
) -> str:
    return build_reflection_evidence_payload(
        domain=domain,
        data_name=data_name,
        attr=attr,
        look_back=look_back,
        pred_window=pred_window,
        current_values=current_values,
        retrieved_examples=retrieved_examples,
        verifier_feedback=verifier_feedback,
    )["block"]


def build_reflection_evidence_payload(
    domain: str,
    data_name: str,
    attr: str,
    look_back: int,
    pred_window: int,
    current_values: Iterable[float],
    retrieved_examples: List[Dict[str, Any]],
    verifier_feedback: str,
) -> Dict[str, Any]:
    payload = build_agentic_evidence_payload(
        domain=domain,
        data_name=data_name,
        attr=attr,
        look_back=look_back,
        pred_window=pred_window,
        current_values=current_values,
        retrieved_examples=retrieved_examples,
        verifier_feedback=verifier_feedback,
        top_k=3,
    )
    payload["trigger"] = "verifier_feedback"
    return payload


def _finite_array(values: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    return arr[np.isfinite(arr)]


def _diagnose(values: np.ndarray) -> Dict[str, Any]:
    if values.size == 0:
        return {
            "trend": "unknown",
            "regime": "unknown",
            "volatility": "unknown",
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


def _plan_queries(diagnostics: Dict[str, Any], verifier_feedback: Optional[str]) -> List[Dict[str, str]]:
    flags = set(diagnostics.get("flags") or [])
    trend = diagnostics.get("trend", "unknown")
    regime = diagnostics.get("regime", "unknown")
    volatility = diagnostics.get("volatility", "unknown")

    queries: List[Dict[str, str]] = [
        {
            "stage": "diagnose_pattern",
            "type": "pattern",
            "uncertainty": "The current temporal pattern must be diagnosed before forecasting.",
            "question": (
                f"Which similar historical patterns match trend={trend}, regime={regime}, "
                f"volatility={volatility}, flags={sorted(flags)}, and how did they evolve?"
            ),
            "judgment": "Use retrieved pattern evolution to anchor the baseline hypothesis, but do not copy values directly.",
        },
        {
            "stage": "form_hypothesis",
            "type": "wisdom",
            "uncertainty": "Several forecast hypotheses may be plausible after pattern diagnosis.",
            "question": "Which successful reasoning strategies apply to this diagnosed pattern and similar retrieved cases?",
            "judgment": (
                "Translate wisdom into a forecast strategy such as recent baseline, seasonal persistence, "
                "mean reversion, moderate drift, or amplitude control."
            ),
        },
    ]

    if _needs_failure_query(diagnostics, verifier_feedback):
        queries.append(
            {
                "stage": "detect_risk",
                "type": "failure",
                "uncertainty": "The current situation or verifier feedback may match known failure modes.",
                "question": (
                    "Which failed cases or preventative rules warn against wrong-trend extrapolation, "
                    "peak overestimation, collapse to a constant, or boundary jumps?"
                ),
                "judgment": "Avoid matched failure modes and revise risky trajectory assumptions before the final forecast.",
            }
        )

    queries.append(
        {
            "stage": "verify_constraints",
            "type": "law",
            "uncertainty": "The final trajectory must satisfy general forecasting constraints.",
            "question": "Which range, smoothness, boundary, finiteness, and length constraints should be enforced?",
            "judgment": "Apply constraints after hypothesis selection and before writing the numeric sequence.",
        }
    )
    return queries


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


def _retrieve_evidence(
    domain: str,
    data_name: str,
    attr: str,
    look_back: int,
    pred_window: int,
    query_type: str,
    examples: List[Dict[str, Any]],
    top_k: int,
) -> List[str]:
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
    return _dedup(evidence)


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


def _load_json(path: Any) -> Any:
    if not path or not isinstance(path, str) or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _summary_to_evidence(summary: Dict[str, Any], query_type: str, idx: Any) -> List[str]:
    out: List[str] = []
    if query_type == "pattern":
        for key in ("common_data_patterns", "key_insights"):
            value = summary.get(key)
            out.extend(_stringify_items(value, f"{key} from case {idx}"))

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


def _stringify_items(value: Any, prefix: str) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [f"{prefix}: {item}" for item in value if str(item).strip()]
    if isinstance(value, dict):
        return [f"{prefix}: {json.dumps(value, ensure_ascii=False)}"]
    text = str(value).strip()
    return [f"{prefix}: {text}"] if text else []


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
