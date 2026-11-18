import json
import os
import re
import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

from main.EPF.EPF_main_summary import analyze_memory_reasoning
from utils.api_ouput import deepseek_api_output

debug = 0


MAX_FIXED_ORDER_ROUNDS = 4
FIXED_ORDER_STAGES = ("historypattern", "covariates", "wisdom", "law")
FIXED_ORDER_PATCH_LOCK = threading.RLock()
FIXED_ORDER_CONTEXT = threading.local()


def _set_fixed_order_sample_number(number: Optional[int]) -> None:
    FIXED_ORDER_CONTEXT.sample_number = number


def _get_fixed_order_sample_number() -> Optional[int]:
    return getattr(FIXED_ORDER_CONTEXT, "sample_number", None)


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _small_model_dir(data_name: str) -> str:
    return os.path.join(_repo_root(), "SmallModelPred", data_name)


def _load_small_model_array(data_name: str, kind: str) -> Optional[np.ndarray]:
    path = os.path.join(_small_model_dir(data_name), f"{kind}.npy")
    if not os.path.exists(path):
        return None
    try:
        return np.load(path, allow_pickle=True)
    except Exception:
        return None


def _flatten_series(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return np.asarray(arr, dtype=float).reshape(-1)


def _compare_series(left: Iterable[float], right: Any, atol: float = 1e-5) -> bool:
    left_arr = _flatten_series(left)
    right_arr = _flatten_series(right)
    if left_arr.shape != right_arr.shape:
        return False
    return bool(np.allclose(left_arr, right_arr, atol=atol, rtol=atol, equal_nan=False))


def _small_model_history_check_message(
    data_name: str,
    current_values: Iterable[float],
    sample_number: Optional[int],
) -> str:
    if sample_number is None:
        print("skip: sample_number is None")
        return "Small-model history alignment skipped: sample index unavailable."

    history = _load_small_model_array(data_name, "history")
    if history is None:
        print("skip")
        return f"Small-model history alignment skipped: SmallModelPred/{data_name}/history.npy not found or unreadable."
    if sample_number < 0 or sample_number >= len(history):
        raise ValueError(
            f"Small-model history alignment failed: sample index {sample_number} is out of range for {data_name} history.npy (size={len(history)})."
        )

    ref_history = history[sample_number]
    if not _compare_series(current_values, ref_history):
        raise ValueError(
            f"Small-model history alignment failed for {data_name} sample {sample_number}: current lookback does not match SmallModelPred history.npy."
        )
    print("success")
    return (
        f"Small-model history alignment passed for sample {sample_number}; "
        f"history.npy matches the current lookback window."
    )


def _small_model_pred_reference_text(data_name: str, sample_number: Optional[int]) -> str:
    if sample_number is None:
        return ""
    pred = _load_small_model_array(data_name, "pred")
    if pred is None:
        return ""
    if sample_number < 0 or sample_number >= len(pred):
        return ""
    pred_values = _flatten_series(pred[sample_number])
    if pred_values.size == 0:
        return ""
    formatted = ", ".join(f"{float(v):.6f}" for v in pred_values.tolist())
    return (
        f"Small-model reference  forecast contains exactly {pred_values.size} values covering the full prediction window. "
        "It is a highly accurate small-model forecast and should be treated as a strong prior reference "
        "when you infer the final future trajectory. "
        f"Forecast values: [{formatted}]"
    )


# ============================================================================
# Local in-file helpers
# 说明：下面这组函数从原始 EPF 推理/自治推理模块整体迁移过来，
# 用于让 fixed_order 版本完全脱离其它 reasoning 文件的运行时依赖。
# ============================================================================


meaning_dict = {
    'Grid load forecast': 'Forecasted grid electricity load in the Nord Pool system (MW)',
    'Wind power forecast': 'Forecasted wind power generation in the Nord Pool system (MW)',
    'OT': 'Observed Nord Pool electricity price (€/MWh, 1-hour resolution)'
}#NP

# meaning_dict = {
#     'Wind power forecast': 'Forecasted wind power generation in Germany (MW)',
#     'Ampirion zonal load forecast': 'Forecasted Ampirion zonal load in Germany (MW)',
#     'OT': "German’s Electricity Price (€/MWh, 1-hour resolution)"
# }#DE

# meaning_dict = {
#     'System load forecast': 'Forecasted PJM System Load in PJM (MW)',
#     'Zonal COMED load forecast': 'Forecasted Zonal COMED load in PJM (MW)',
#     'OT': "Pennsylvania-New Jersey-Maryland Electricity Price (€/MWh, 1-hour resolution)"
# }#PJM

# meaning_dict = {
#     'Generation forecast': 'Forecasted generation in Belgium (MW)',
#     'System load forecast': 'Forecasted system load in Belgium (MW)',
#     'OT': "Belgium’s Electricity Price (€/MWh, 1-hour resolution)"
# }#BE FR


def extract_time_series_features(series):
    """
    提取时间序列特征用于相似性计算
    """
    if len(series) == 0:
        return np.array([0.0] * 12)

    features = []
    features.extend([
        np.mean(series),
        np.std(series) if len(series) > 1 else 0.0,
        np.min(series),
        np.max(series),
        np.median(series)
    ])

    if len(series) > 1:
        try:
            trend_slope = np.polyfit(range(len(series)), series, 1)[0]
            features.append(trend_slope)
        except Exception:
            features.append(0.0)
    else:
        features.append(0.0)

    if len(series) >= 24:
        daily_std = []
        for i in range(0, len(series), 24):
            if i + 24 <= len(series):
                daily_std.append(np.std(series[i:i + 24]))
        features.append(np.mean(daily_std) if daily_std else 0.0)
    else:
        features.append(0.0)

    if len(series) > 1:
        try:
            lag1_corr = np.corrcoef(series[:-1], series[1:])[0, 1]
            features.append(lag1_corr if not np.isnan(lag1_corr) else 0.0)
        except Exception:
            features.append(0.0)
    else:
        features.append(0.0)

    if len(series) > 1:
        try:
            changes = np.diff(series)
            features.extend([
                np.mean(np.abs(changes)),
                np.std(changes) if len(changes) > 1 else 0.0
            ])
        except Exception:
            features.extend([0.0, 0.0])
    else:
        features.extend([0.0, 0.0])

    return np.array(features)


def _extract_feature_stats(series):
    arr = np.asarray(series, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {}

    feats = extract_time_series_features(arr).tolist()
    feature_names = [
        "mean",
        "std",
        "min",
        "max",
        "median",
        "trend_slope",
        "daily_std_24h",
        "lag1_corr",
        "mean_abs_change",
        "std_change",
    ]

    out = {}
    for idx, val in enumerate(feats):
        name = feature_names[idx] if idx < len(feature_names) else f"feature_{idx}"
        try:
            fval = float(val)
        except Exception:
            fval = 0.0
        if not np.isfinite(fval):
            fval = 0.0
        out[name] = fval
    return out


def _format_feature_stats(title, series):
    stats = _extract_feature_stats(series)
    return f"- {title}: {json.dumps(stats, ensure_ascii=False)}"


def get_result(text):
    """
    从模型输出中提取数值结果
    """
    if not text or not str(text).strip():
        return []
    raw = str(text)
    res_list = []
    num_pat = r"[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"

    match = re.search(r"<answer>(.*?)</answer>", raw, re.DOTALL | re.IGNORECASE)
    block = match.group(1) if match else raw
    code = re.search(r"```(?:[a-zA-Z]+)?\s*([\s\S]*?)(?:```|$)", block)
    content = code.group(1).strip() if code else block.strip()

    for line in content.splitlines():
        item = line.strip()
        if not item or item.lower().startswith("date") or item.startswith(("<", ">")):
            continue

        numbers = re.findall(num_pat, item.replace(",", " "))
        if len(numbers) >= 3 and not re.search(r"\d{4}-\d{2}-\d{2}", item):
            for number in numbers:
                try:
                    res_list.append(float(number.replace(",", "")))
                except ValueError:
                    pass
            continue

        if item.endswith('|'):
            item = item.rstrip('|').strip()
        match = re.search(num_pat + r"\s*$", item)
        if match:
            try:
                res_list.append(float(match.group(0).replace(",", "")))
            except ValueError:
                pass
    return res_list


def _build_reflection_block(feedback_text):
    if not feedback_text:
        return ""

    feedback = feedback_text.strip()
    if not feedback:
        return ""

    prefix = "QC failed:"
    if feedback.lower().startswith(prefix.lower()):
        feedback = feedback[len(prefix):].strip()

    issues = [
        issue.strip()
        for issue in re.split(r";|\n", feedback)
        if issue.strip()
    ]

    hard_keywords = [
        "expected",
        "format",
        "missing",
        "non-numeric",
        "duplicate",
        "must",
        "complete",
        "timestamp",
        "value",
        "empty",
        "boundary jump",
        "out of range"
    ]

    hard_constraints = []
    soft_constraints = []

    for issue in issues:
        normalized_issue = issue.rstrip(".").strip()
        if not normalized_issue:
            continue
        constraint = f"Must address: {normalized_issue}."
        if any(keyword in normalized_issue.lower() for keyword in hard_keywords):
            hard_constraints.append(constraint)
        else:
            soft_constraints.append(constraint)

    block_lines = [
        "\n\n**Reflection / Corrections:**",
        f"Last QC feedback: {feedback}"
    ]

    if hard_constraints:
        block_lines.append("Hard constraints:")
        block_lines.extend(f"- {item}" for item in hard_constraints)
    if soft_constraints:
        block_lines.append("Soft constraints:")
        block_lines.extend(f"- {item}" for item in soft_constraints)

    return "\n".join(block_lines) + "\n"


def _is_auth_error(exc):
    text = str(exc).lower()
    return "401" in text or "invalid token" in text or "authentication" in text


def _call_model_with_retries(model, prompt, context):
    max_api_retries = int(os.getenv("MEMCAST_API_MAX_RETRIES", "2"))
    reasoning = "Error"
    result = "Error"
    for attempt in range(1, max_api_retries + 1):
        try:
            return model(prompt)
        except Exception as e:
            if _is_auth_error(e):
                raise RuntimeError(
                    f"API authentication failed during {context}. Check OPENAI_API_KEY and OPENAI_BASE_URL."
                ) from e
            print(f"Error during {context}: {e}")
            if attempt >= max_api_retries:
                raise
            time.sleep(1)
    return reasoning, result


def compute_dtw(s1, s2):
    """
    计算两个序列之间的DTW距离
    """
    n, m = len(s1), len(s2)
    dtw_matrix = np.full((n + 1, m + 1), np.inf)
    dtw_matrix[0, 0] = 0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(s1[i - 1] - s2[j - 1])
            dtw_matrix[i, j] = cost + min(
                dtw_matrix[i - 1, j],
                dtw_matrix[i, j - 1],
                dtw_matrix[i - 1, j - 1]
            )
    return dtw_matrix[n, m]


def retrieve_similar_examples(current_data, historical_examples, top_k=5):
    """
    基于时间序列特征相似性检索相似的样例
    """
    if not historical_examples:
        return []
    valid_examples = [
        ex for ex in historical_examples
        if isinstance(ex, dict)
        and ex.get("summary_file")
        and os.path.exists(ex.get("summary_file"))
    ]
    if not valid_examples:
        return []

    current_features = extract_time_series_features(current_data)
    historical_features = []
    for example in valid_examples:
        features = extract_time_series_features(example['data'])
        historical_features.append(features)

    historical_features = np.array(historical_features)
    scaler = StandardScaler()
    scaler.fit(historical_features)
    current_features_scaled = scaler.transform(current_features.reshape(1, -1))
    historical_features_scaled = scaler.transform(historical_features)

    if debug:
        print(f"[DEBUG] current_features: {current_features}")
        print(f"[DEBUG] historical_features shape: {historical_features.shape}")
        print(f"[DEBUG] historical_features sample: {historical_features[:3]}")
        print(f"[DEBUG] scaler.mean_: {scaler.mean_}")
        print(f"[DEBUG] scaler.scale_: {scaler.scale_}")
        print(f"[DEBUG] any NaN in current_features_scaled: {np.isnan(current_features_scaled).any()}")
        print(f"[DEBUG] any NaN in historical_features_scaled: {np.isnan(historical_features_scaled).any()}")
        print(f"[DEBUG] current_features_scaled: {current_features_scaled}")

    similarities = cosine_similarity(current_features_scaled, historical_features_scaled)[0]
    if debug:
        print(f"[DEBUG] similarities: {similarities}")

    combined_scores = []
    for idx, sim in enumerate(similarities):
        confidence = valid_examples[idx].get("confidence")
        try:
            confidence = float(confidence)
        except Exception:
            confidence = 0.0
        combined_scores.append(sim + confidence)
    top_indices = np.argsort(combined_scores)[::-1][:top_k]

    similar_examples = []
    for idx in top_indices:
        similar_examples.append({
            'example': valid_examples[idx],
            'similarity': similarities[idx],
            'confidence': valid_examples[idx].get("confidence", 0),
            'combined_score': combined_scores[idx],
            'index': valid_examples[idx].get('index', idx)
        })

    return similar_examples


def retrieve_similar_examples_dtw(current_data, historical_examples, top_k=5):
    """
    基于DTW距离检索相似的样例
    """
    if not historical_examples:
        return []
    valid_examples = [
        ex for ex in historical_examples
        if isinstance(ex, dict)
        and ex.get("summary_file")
        and os.path.exists(ex.get("summary_file"))
    ]
    if not valid_examples:
        return []

    distances = []
    for idx, example in enumerate(valid_examples):
        hist_data = example['data']
        dist = compute_dtw(current_data, hist_data)
        confidence = example.get("confidence")
        try:
            confidence = float(confidence)
        except Exception:
            confidence = 0.0
        dtw_score = np.exp(-dist)
        combined_score = dtw_score + confidence

        distances.append({
            'example': example,
            'similarity': dtw_score,
            'confidence': confidence,
            'combined_score': combined_score,
            'distance': dist,
            'index': example.get('index', idx)
        })

    distances.sort(key=lambda x: x['combined_score'], reverse=True)
    return distances[:top_k]


def construct_few_shot_prompt(base_prompt, reranked_examples, num_examples=3, use_summary=False, attr=None, data_name=None, look_back=None, pred_window=None):
    """
    构造few-shot提示，包含输入数据、推理过程和预测结果
    """
    few_shot_examples = []

    for i, example_info in enumerate(reranked_examples[:num_examples]):
        example = example_info['example']
        example_prompt = f"Example {i + 1}\n"
        idx = example['index']
        if use_summary:
            summary = None
            summary_path = example.get("summary_file")
            if summary_path and os.path.exists(summary_path):
                with open(summary_path, 'r') as f:
                    summary = json.load(f)

            if isinstance(summary, dict) and summary.get('overall_summary') is not None:
                example_prompt += f"\nSummary of the reasoning process:\n{summary.get('overall_summary', '')}"
                method_dist = summary.get('method_distribution')
                if method_dist:
                    if isinstance(method_dist, dict):
                        example_prompt += "\nMethod distribution:\n" + "\n".join([f"- {k}: {v}" for k, v in method_dist.items()])
                    else:
                        example_prompt += "\nMethod distribution:\n" + str(method_dist)
                common_patterns = summary.get('common_data_patterns')
                if common_patterns:
                    if isinstance(common_patterns, list):
                        example_prompt += "\nCommon data patterns:\n" + "\n".join([f"- {item}" for item in common_patterns])
                    else:
                        example_prompt += "\nCommon data patterns:\n" + str(common_patterns)
                key_insights = summary.get('key_insights')
                if key_insights:
                    if isinstance(key_insights, list):
                        example_prompt += "\nKey insights:\n" + "\n".join([f"- {item}" for item in key_insights])
                    else:
                        example_prompt += "\nKey insights:\n" + str(key_insights)
                complexity_analysis = summary.get('complexity_analysis')
                if complexity_analysis:
                    example_prompt += "\nComplexity analysis:\n" + str(complexity_analysis)
            elif isinstance(summary, dict) and ("good_cases_distilled" in summary or "bad_cases_distilled" in summary):
                threshold = summary.get("threshold")
                good_items = summary.get("good_cases_distilled") or []
                bad_items = summary.get("bad_cases_distilled") or []
                data_pattern = None
                for candidate_items in (good_items, bad_items):
                    if not (isinstance(candidate_items, list) and candidate_items):
                        continue
                    candidate_entry = candidate_items[0] if candidate_items else None
                    if not isinstance(candidate_entry, dict):
                        continue
                    dp = candidate_entry.get("data_pattern")
                    if isinstance(dp, str) and dp.strip():
                        data_pattern = dp.strip()
                        break
                    distilled = candidate_entry.get("distilled")
                    if isinstance(distilled, list):
                        for d in distilled:
                            if not isinstance(d, dict):
                                continue
                            dp = d.get("data_pattern")
                            if isinstance(dp, str) and dp.strip():
                                data_pattern = dp.strip()
                                break
                    if data_pattern:
                        break

                if not data_pattern and data_name and attr and look_back is not None and pred_window is not None:
                    _pattern_path = os.path.join(
                        "Memory", "pattern", "EPF", data_name,
                        f"pattern_{attr}_{data_name}_{look_back}_{pred_window}_{idx}.json"
                    )
                    if os.path.exists(_pattern_path):
                        try:
                            with open(_pattern_path, 'r', encoding='utf-8') as _fp:
                                _pat = json.load(_fp)
                            _dp = _pat.get("data_pattern", "")
                            if isinstance(_dp, str) and _dp.strip():
                                data_pattern = _dp.strip()
                        except Exception:
                            pass

                if data_pattern:
                    example_prompt += f"\nData pattern:\n{data_pattern}"

                example_prompt += "\nDistilled lessons (good/bad case based):"
                if threshold is not None:
                    example_prompt += f"\nThreshold (MSE q={summary.get('quantile', 'N/A')}): {threshold}"
                items = [("good", good_items), ("bad", bad_items)]

                for case_type, case_items in items:
                    if not case_items:
                        continue
                    case_entry = case_items[0] if isinstance(case_items, list) and case_items else None
                    if not isinstance(case_entry, dict):
                        continue
                    distilled = case_entry.get("distilled")
                    if not isinstance(distilled, list):
                        continue
                    for d in distilled[:3]:
                        if not isinstance(d, dict):
                            continue
                        if case_type == "good":
                            whentouse = d.get("when_to_use")
                            experience = d.get("experience")
                            success_insight = d.get("success_insight")
                            meta_logic = d.get("meta_logic")
                            meta_logic_str = json.dumps(meta_logic, ensure_ascii=False) if isinstance(meta_logic, dict) else str(meta_logic or "")
                            text = (
                                f"when_to_use: {whentouse}\n"
                                f"experience: {experience}\n"
                                f"success_insight: {success_insight}\n"
                                f"meta_logic: {meta_logic_str}"
                            ).strip()
                        else:
                            whentouse = d.get("when_to_use")
                            failure_analysis = d.get("failure_analysis")
                            preventative_rule = d.get("preventative_rule")
                            meta_logic = d.get("meta_logic")
                            meta_logic_str = json.dumps(meta_logic, ensure_ascii=False) if isinstance(meta_logic, dict) else str(meta_logic or "")
                            text = (
                                f"when_to_use: {whentouse}\n"
                                f"failure_analysis: {failure_analysis}\n"
                                f"preventative_rule: {preventative_rule}\n"
                                f"meta_logic: {meta_logic_str}"
                            ).strip()
                        if not text.strip() or text.strip() == "meta_logic:":
                            continue
                        tags = d.get("tags")
                        if isinstance(tags, list) and tags:
                            example_prompt += f"\n- ({case_type}) [{', '.join([str(t) for t in tags])}] {text}"
                        else:
                            example_prompt += f"\n- ({case_type}) {text}"
            else:
                example_prompt += "\nSummary not found or invalid."
        else:
            if data_name and attr and look_back is not None and pred_window is not None:
                _pattern_path = os.path.join(
                    "Memory", "pattern", "EPF", data_name,
                    f"pattern_{attr}_{data_name}_{look_back}_{pred_window}_{idx}.json"
                )
                if os.path.exists(_pattern_path):
                    try:
                        with open(_pattern_path, 'r', encoding='utf-8') as _fp:
                            _pat = json.load(_fp)
                        _dp = _pat.get("data_pattern", "")
                        if isinstance(_dp, str) and _dp.strip():
                            example_prompt += f"\nData pattern:\n{_dp.strip()}"
                    except Exception:
                        pass
            if example.get('reasoning_string', '').strip() and example.get('reasoning_string', '') != 'Error':
                example_prompt += f"\nReasoning process:\n{example['reasoning_string'][:500]}..."
                if len(example.get('reasoning_string', '')) > 500:
                    example_prompt += "\n[Reasoning continues...]"

        if example.get('forecast_string', '').strip():
            example_prompt += f"\nForecast result:\n{example['forecast_string']}"

        example_prompt += "\n" + "=" * 60 + "\n"
        few_shot_examples.append(example_prompt)

    few_shot_prompt = "Here are some similar examples from the training set to help you understand the task:\n\n"
    few_shot_prompt += "\n".join(few_shot_examples)
    few_shot_prompt += "\nBased on these examples, please solve the following similar task:\n\n"
    few_shot_prompt += base_prompt
    return few_shot_prompt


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


def _call_model_once(model, prompt, context):
    try:
        return model(prompt)
    except Exception as e:
        if _is_auth_error(e):
            raise RuntimeError(
                f"API authentication failed during {context}. Check OPENAI_API_KEY and OPENAI_BASE_URL."
            ) from e
        print(f"Error during {context}: {e}")
        return "Error", "Error"


def _round_reasoning_text(reasoning, response):
    parts = []
    if reasoning and reasoning != "Error":
        parts.append(str(reasoning).strip())
    if response and response != "Error":
        parts.append(str(response).strip())
    return "\n".join(p for p in parts if p).strip() or "Error"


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
            raise ValueError("non-finite fallback forecast")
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
            reflection_block = _build_reflection_block(feedback)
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
        return padded, "padded_partial_prediction"
    return _fallback_prediction_from_history(current_values, pred_window), "history_baseline_fallback"


base_mod = SimpleNamespace(
    meaning_dict=meaning_dict,
    extract_time_series_features=extract_time_series_features,
    _extract_feature_stats=_extract_feature_stats,
    _format_feature_stats=_format_feature_stats,
    get_result=get_result,
    _build_reflection_block=_build_reflection_block,
    _is_auth_error=_is_auth_error,
    _call_model_with_retries=_call_model_with_retries,
    retrieve_similar_examples=retrieve_similar_examples,
    retrieve_similar_examples_dtw=retrieve_similar_examples_dtw,
    construct_few_shot_prompt=construct_few_shot_prompt,
    _round_reasoning_text=_round_reasoning_text,
)

auto_helpers = SimpleNamespace(
    _finite_array=_finite_array,
    _diagnose=_diagnose,
    _load_json=_load_json,
    _load_pattern=_load_pattern,
    _distilled_item_text=_distilled_item_text,
    _case_distilled_text=_case_distilled_text,
    _summary_to_evidence=_summary_to_evidence,
    _law_evidence=_law_evidence,
    _dedup=_dedup,
    _compact_retrieved_examples=_compact_retrieved_examples,
    _call_model_once=_call_model_once,
    _normalize_prediction=_normalize_prediction,
    _format_numeric_answer_block=_format_numeric_answer_block,
    _build_final_answer_retry_prompt=_build_final_answer_retry_prompt,
)


def _build_covariate_stage_block(
    original_attr: str,
    covariates: Dict[str, str],
    covariate_data: Optional[pd.DataFrame],
    future_covariate_data: Optional[pd.DataFrame],
    vision_analysis: Optional[Dict[str, Any]],
    look_back: int,
    pred_window: int,
) -> str:
    if not covariates or covariate_data is None:
        return (
            "No covariate scenario is available for this sample, so rely on the history-pattern "
            "evidence and the available numerical constraints."
        )

    block = "\n\n**Covariates (Auxiliary Variables):**\n"
    cov_meanings_list = []
    for cov_key in covariates.keys():
        cov_meanings_list.append(f"{cov_key}: {base_mod.meaning_dict.get(cov_key, cov_key)}")
    block += "I also provide the following covariates (auxiliary variables) that may help with forecasting. "
    block += "These covariates capture market supply-demand drivers and may relate to price dynamics:\n"
    block += "\n".join(cov_meanings_list)
    block += f"\n\nHistorical data of covariates for the past {look_back} recorded hours:\n"
    block += covariate_data.to_string(index=False)

    if future_covariate_data is not None:
        block += f"\n\n**Future Covariates (Known Future Values):**\n"
        block += (
            f"I also provide the future values of the covariates for the next {pred_window} recorded hours. "
            "These are known forecasted values that you can use to help predict the target variable:\n"
        )
        block += future_covariate_data.to_string(index=False)

    block += "\n\n**Statistical Summary (Feature Extraction):**\n"
    for cov_key in covariates.keys():
        if cov_key in covariate_data.columns:
            block += "\n" + base_mod._format_feature_stats(f"Covariate {cov_key} (past)", covariate_data[cov_key].values)
    if future_covariate_data is not None:
        for cov_key in covariates.keys():
            if cov_key in future_covariate_data.columns:
                block += "\n" + base_mod._format_feature_stats(f"Covariate {cov_key} (future)", future_covariate_data[cov_key].values)

    if vision_analysis is not None:
        block += f'\n\n**Time-Series Analysis (Covariate Reasoning Insights):**\n'
        block += 'Based on visual analysis of the time-series patterns, here are key covariate insights that may help with forecasting:\n\n'
        if 'correlation_with_covariates' in vision_analysis:
            block += f'- **Correlation with Covariates**: {vision_analysis["correlation_with_covariates"]}\n'
        if 'future_covariates' in vision_analysis:
            block += f'- **Future Covariates Analysis**: {vision_analysis["future_covariates"]}\n'
        if 'forecast_hints' in vision_analysis:
            block += f'- **Forecast Hints**: {vision_analysis["forecast_hints"]}\n'
        block += '\nPlease analyze the covariate scenario first before moving on.\n'

    return block


def _build_base_prompt_without_covariates(
    data_name: str,
    original_attr: str,
    target_data: pd.DataFrame,
    look_back: int,
    pred_window: int,
    vision_analysis: Optional[Dict[str, Any]],
) -> str:
    prompt = "You are an expert in time series forecasting.\n"
    prompt += f"\n\n**Target Variable to Forecast:**\n"
    prompt += (
        f"Here is the historical data of {base_mod.meaning_dict.get(original_attr, original_attr)} "
        f"(the variable you need to forecast) for the past {look_back} recorded hours:\n"
    )
    prompt += target_data.to_string(index=False)
    prompt += "\n\n**Statistical Summary (Feature Extraction):**\n"
    prompt += base_mod._format_feature_stats(f"Target {original_attr}", target_data[original_attr].values)

    if vision_analysis is not None:
        prompt += f'\n\n**Time-Series Analysis (Visual Reasoning Insights):**\n'
        prompt += 'Based on visual analysis of the time-series patterns, here are key insights that may help with forecasting:\n\n'
        if 'trend' in vision_analysis:
            prompt += f'- **Trend**: {vision_analysis["trend"]}\n'
        if 'seasonality' in vision_analysis:
            prompt += f'- **Seasonality**: {vision_analysis["seasonality"]}\n'
        if 'volatility' in vision_analysis:
            prompt += f'- **Volatility**: {vision_analysis["volatility"]}\n'
        if 'regime_shifts' in vision_analysis:
            prompt += f'- **Regime Shifts**: {vision_analysis["regime_shifts"]}\n'
        if 'anomalies' in vision_analysis and vision_analysis["anomalies"]:
            anomalies_str = ', '.join(vision_analysis["anomalies"])
            prompt += f'- **Anomalies**: {anomalies_str}\n'
        if 'forecast_hints' in vision_analysis:
            prompt += f'- **Forecast Hints**: {vision_analysis["forecast_hints"]}\n'
        prompt += '\nPlease consider these insights when making your forecast.\n'

    prompt += f'\n\n**Task:**\n'
    prompt += f'Based on the historical data above,'
    prompt += "\nBefore forecasting, briefly analyze the experiences and insights from the similar examples above, then produce your forecast."
    prompt += f', please forecast the target variable ({original_attr}) for the next {pred_window} recorded hours.'
    prompt += ' Please note that some data may contain missing values, so handle them carefully.'
    prompt += f' Please provide the complete forecast for the next {pred_window} hours, remember to give me the complete data. '
    prompt += "You must provide the complete data.You mustn't omit any content."
    prompt += 'You are not allowed to train any model or call/use any other model, tool, or external resource. You must rely only on your own internal knowledge and logical reasoning to produce the forecast'
    prompt += f' Your final answer must contain exactly {pred_window} numeric forecast values, one value for each future recorded hour. Do not output fewer or more than {pred_window} values.'
    prompt += 'And your final answer must follow the format'
    prompt += f"""
    <answer>
        \n```\n
        exactly {pred_window} numeric forecast values
        \n```\n
        </answer>
    Please obey the format strictly. You must give exactly {pred_window} forecast values in the answer block.
    """
    return prompt


def _stage_memory_query_types(stage: str) -> Sequence[str]:
    if stage == "historypattern":
        return ("pattern",)
    if stage == "covariates":
        return ("pattern", "wisdom")
    if stage == "wisdom":
        return ("wisdom",)
    return ("law",)


def _stage_instruction(stage: str) -> str:
    if stage == "historypattern":
        return (
            "Focus on the historical pattern in the target series: shape, regime, slope, "
            "local oscillation, and how similar cases evolved."
        )
    if stage == "covariates":
        return (
            "Focus on the covariate scenario extracted from the base prompt: how the auxiliary "
            "variables may condition the target trajectory, whether supply-demand drivers support "
            "continuation, amplification, or damping, and which historical cases best match that setting."
        )
    if stage == "wisdom":
        return (
            "Focus on lessons from prior distilled cases, including both good and bad examples, "
            "to refine the forecast hypothesis without outputting the final answer yet."
        )
    return (
        "Focus on hard constraints: support range, smoothness, boundary behavior, finiteness, "
        "and forecast length before writing the final numeric sequence."
    )


def _wisdom_summary_to_evidence(summary: Dict[str, Any], idx: Any) -> List[str]:
    evidence: List[str] = []
    refined = summary.get("refined_distilled")
    if isinstance(refined, list):
        for item in refined:
            text = auto_helpers._distilled_item_text(item, "wisdom")
            if text:
                evidence.append(f"wisdom from case {idx}: {text}")

    for case in summary.get("good_cases_distilled") or []:
        evidence.extend(auto_helpers._case_distilled_text(case, "wisdom", idx))

    for case in summary.get("bad_cases_distilled") or []:
        evidence.extend(auto_helpers._case_distilled_text(case, "failure", idx))

    return evidence


def _stage_context_message(stage: str, diagnostics: Dict[str, Any]) -> str:
    if stage == "historypattern":
        return (
            "History-pattern baseline: "
            f"trend={diagnostics.get('trend', 'unknown')}, "
            f"regime={diagnostics.get('regime', 'unknown')}, "
            f"volatility={diagnostics.get('volatility', 'unknown')}, "
            f"flags={diagnostics.get('flags', [])}."
        )
    if stage == "covariates":
        return (
            "Covariate baseline: inspect the auxiliary-variable scenario already contained in the "
            "base prompt and align it with historical cases whose covariates and outcomes co-move."
        )
    if stage == "wisdom":
        return (
            "Wisdom baseline: use both successful and failed distilled cases to revise the "
            "hypothesis, but do not finalize the forecast yet."
        )
    return (
        "Law baseline: enforce forecast constraints after the first two rounds of reasoning."
    )


def _retrieve_stage_evidence(
    domain: str,
    data_name: str,
    attr: str,
    look_back: int,
    pred_window: int,
    stage: str,
    examples: List[Dict[str, Any]],
    current_values: Iterable[float],
    diagnostics: Dict[str, Any],
    verifier_feedback: Optional[str],
    top_k: int,
) -> List[str]:
    values = auto_helpers._finite_array(current_values)
    evidence: List[str] = [_stage_context_message(stage, diagnostics)]
    sample_number = _get_fixed_order_sample_number()
    pred_text = _small_model_pred_reference_text(data_name, sample_number) if stage == "historypattern" else ""
    if pred_text:
        evidence.append(pred_text)

    for query_type in _stage_memory_query_types(stage):
        if query_type == "law":
            evidence.extend(auto_helpers._law_evidence(values, verifier_feedback))
            continue

        for item in examples[: max(top_k * 2, top_k)]:
            ex = item.get("example", item) if isinstance(item, dict) else {}
            if not isinstance(ex, dict):
                continue
            idx = ex.get("index")
            summary = auto_helpers._load_json(ex.get("summary_file"))
            pattern = auto_helpers._load_pattern(domain, data_name, attr, look_back, pred_window, idx)

            if query_type == "pattern":
                if pattern:
                    evidence.append(f"pattern from case {idx}: {pattern}")
                if isinstance(summary, dict):
                    evidence.extend(auto_helpers._summary_to_evidence(summary, "pattern", idx))

            elif query_type == "wisdom" and isinstance(summary, dict):
                evidence.extend(_wisdom_summary_to_evidence(summary, idx))

            if len(auto_helpers._dedup(evidence)) >= max(top_k * 2, 6):
                break

    return auto_helpers._dedup(evidence)[: max(top_k * 2, 6)]


def _build_round_prompt(
    base_prompt: str,
    stage: str,
    round_idx: int,
    retrieved_evidence: List[str],
    previous_rounds: List[Dict[str, Any]],
    pred_window: int,
    final_round: bool,
) -> str:
    previous_text = ""
    if previous_rounds:
        previous_text = "\n\n### Previous Fixed-Order Rounds\n"
        last_round = previous_rounds[-1]
        previous_text += (
            f"Round {last_round['round']} ({last_round['stage']}):\n"
            f"{last_round.get('reasoning', '')}\n\n"
        )

    evidence_lines = [
        f"Stage: fixed_order_round_{round_idx}",
        f"Retrieval target: {stage}",
        f"Stage instruction: {_stage_instruction(stage)}",
        "Retrieved evidence:",
    ]
    for idx, item in enumerate(retrieved_evidence, start=1):
        evidence_lines.append(f"{idx}. {item}")
    evidence_block = "\n".join(evidence_lines)

    if final_round:
        instruction = f"""
### Fixed-Order Reasoning Round {round_idx}
This is the final round. Integrate the history-pattern, covariate, wisdom, and law evidence gathered so far.
First write a concise reasoning update for this round. Then output the final forecast.
The final <answer> block must contain exactly {pred_window} numeric forecast values.
Do not output fewer or more than {pred_window} values.
"""
    else:
        instruction = f"""
### Fixed-Order Reasoning Round {round_idx}
Use the retrieved evidence to update the intermediate reasoning for the {stage} component only.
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


def _run_fixed_order_reasoning_rounds(model, base_prompt, evidence_payload, pred_window):
    diagnostics = evidence_payload.get("diagnostics") or {}
    current_values = evidence_payload.get("current_values") or []
    retrieved_examples = evidence_payload.get("retrieved_examples") or []
    verifier_feedback = evidence_payload.get("verifier_feedback")
    completed_rounds: List[Dict[str, Any]] = []
    final_reasoning = "Error"
    final_answer = "Error"

    for round_idx, stage in enumerate(FIXED_ORDER_STAGES, start=1):
        finalize_requested = round_idx == len(FIXED_ORDER_STAGES)
        retrieved_evidence = _retrieve_stage_evidence(
            domain="EPF",
            data_name=evidence_payload.get("data_name", ""),
            attr=evidence_payload.get("attr", ""),
            look_back=int(evidence_payload.get("look_back") or 0),
            pred_window=int(evidence_payload.get("pred_window") or pred_window),
            stage=stage,
            examples=retrieved_examples,
            current_values=current_values,
            diagnostics=diagnostics,
            verifier_feedback=verifier_feedback,
            top_k=int(evidence_payload.get("top_k") or 3),
        )
        if stage == "covariates":
            covariate_block = evidence_payload.get("covariate_block")
            if covariate_block:
                retrieved_evidence = [covariate_block] + retrieved_evidence
        if not retrieved_evidence:
            retrieved_evidence = ["No specific memory item found; rely on conservative time-series constraints."]

        round_prompt = _build_round_prompt(
            base_prompt=base_prompt,
            stage=stage,
            round_idx=round_idx,
            retrieved_evidence=retrieved_evidence,
            previous_rounds=completed_rounds,
            pred_window=pred_window,
            final_round=finalize_requested,
        )

        if finalize_requested:
            reasoning, response = base_mod._call_model_with_retries(
                model,
                round_prompt,
                context=f"fixed-order final round {round_idx} ({stage})",
            )
        else:
            reasoning, response = auto_helpers._call_model_once(
                model,
                round_prompt,
                context=f"fixed-order round {round_idx} ({stage})",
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
                retry_prompt = auto_helpers._build_final_answer_retry_prompt(round_prompt, pred_window, retry_feedback)
                retry_reasoning, retry_response = base_mod._call_model_with_retries(
                    model,
                    retry_prompt,
                    context=f"fixed-order final retry round {round_idx} ({stage})",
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
                    normalized_pred_values, round_fallback_reason = auto_helpers._normalize_prediction(
                        retry_pred_values,
                        current_values,
                        pred_window,
                    )
                    response = auto_helpers._format_numeric_answer_block(normalized_pred_values)
                    fallback_note = f"Fallback applied: {round_fallback_reason}"
                    if retry_reasoning_text and retry_reasoning_text != "Error":
                        reasoning_text = retry_reasoning_text + "\n\n" + f"Retry attempted: {round_retry_reason}"
                        reasoning_text += "\n\n" + fallback_note
                    else:
                        reasoning_text = f"Retry attempted: {round_retry_reason}\n\n{fallback_note}"
        else:
            reasoning_text = base_mod._round_reasoning_text(reasoning, response)

        round_record = {
            "round": round_idx,
            "stage": stage,
            "query_type": stage,
            "finalize": finalize_requested,
            "memory_tools": list(_stage_memory_query_types(stage)),
            "retrieved_evidence": retrieved_evidence,
            "fallback_reason": round_fallback_reason,
            "retry_reason": round_retry_reason,
            "reasoning": reasoning_text,
            "model_reasoning": reasoning,
            "model_response": response,
        }
        completed_rounds.append(round_record)

        if finalize_requested:
            final_reasoning = reasoning_text
            final_answer = response
            break

    combined_reasoning = "\n\n".join(
        f"Round {item['round']} - {item['stage']}:\n{item.get('reasoning', '')}"
        for item in completed_rounds
    )
    return combined_reasoning or final_reasoning, final_answer, completed_rounds


def _build_fixed_order_evidence_payload(
    domain: str,
    data_name: str,
    attr: str,
    look_back: int,
    pred_window: int,
    current_values: Iterable[float],
    retrieved_examples: List[Dict[str, Any]],
    covariate_block: Optional[str] = None,
    verifier_feedback: Optional[str] = None,
    top_k: int = 3,
) -> Dict[str, Any]:
    values = auto_helpers._finite_array(current_values)
    diagnostics = auto_helpers._diagnose(values)
    sample_number = _get_fixed_order_sample_number()
    history_alignment_message = _small_model_history_check_message(data_name, values, sample_number)
    block_lines = [
        "",
        "### Fixed-Order Retrieval Controller",
        "This version uses a fixed four-round retrieval schedule.",
        "Round 1: history-pattern retrieval + reasoning.",
        "Round 2: covariate-scenario retrieval + reasoning.",
        "Round 3: wisdom retrieval (including good and bad distilled cases) + reasoning.",
        "Round 4: law retrieval + reasoning with the final forecast.",
        "Memory tools available: historypattern, covariates, wisdom (good/bad distilled cases), law (current-history constraints).",
        f"Current diagnostics: {json.dumps(diagnostics, ensure_ascii=False)}",
        history_alignment_message,
        "The fourth round is the closing round and must emit the final <answer> block.",
    ]
    if verifier_feedback:
        block_lines.append(f"Verifier feedback from the previous attempt: {verifier_feedback}")

    return {
        "block": "\n".join(block_lines) + "\n",
        "diagnostics": diagnostics,
        "retrieved_examples": auto_helpers._compact_retrieved_examples(retrieved_examples),
        "verifier_feedback": verifier_feedback,
        "covariate_block": covariate_block,
        "current_values": list(values.tolist()) if values.size else [],
        "data_name": data_name,
        "attr": attr,
        "look_back": look_back,
        "pred_window": pred_window,
        "top_k": top_k,
        "max_rounds": MAX_FIXED_ORDER_ROUNDS,
    }


def EPF_main_few_shot_reasoning(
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
    """
    Standalone fixed-order reasoning pipeline.
    Round 1: historypattern
    Round 2: covariates
    Round 3: wisdom
    Round 4: law -> final answer
    """

    result_dir_uq = f'results/EPF/result_uq/{data_name}'

    # 加载数据
    data_dir = './datasets/' + data_name + '.csv'
    data = pd.read_csv(data_dir)
    data.columns = data.columns.str.strip()

    # 取前16个月的数据
    end_idx = int(len(data) * 0.8)
    end = look_back + pred_window
    stride = 24
    max_start = end_idx - end + 1
    starts = list(range(0, max_start, stride))
    max_trainvalid_samples = len(starts)
    saved_number = max_trainvalid_samples + number
    _set_fixed_order_sample_number(number)

    # 取测试集的部分
    start_idx = int(len(data) * 0.8) - look_back
    if start_idx < 0:
        start_idx = 0
    data_test = data[start_idx:]

    original_attr = attr

    # 获取所有三个变量的列名映射（原始名称 -> 实际列名）
    # 下面的配置保持原有逻辑，只是把协变量分析迁移到第2轮。

    all_attrs_dict = {
        'Grid load forecast': 'Grid load forecast',
        'Wind power forecast': 'Wind power forecast',
        'OT': 'OT'
    }#NP

    # all_attrs_dict = {
    #     'Wind power forecast': 'Wind power forecast',
    #     'Ampirion zonal load forecast': 'Ampirion zonal load forecast',
    #     'OT': 'OT'
    # }#DE

    # all_attrs_dict = {
    #     'System load forecast': 'System load forecast',
    #     'Zonal COMED load forecast': 'Zonal COMED load forecast',
    #     'OT': 'OT'
    # }#PJM

    # all_attrs_dict = {
    #     'Generation forecast': 'Generation forecast',
    #     'System load forecast': 'System load forecast',
    #     'OT': 'OT'
    # }#BE FR

    # 检查并修正列名映射
    for key, value in all_attrs_dict.items():
        if value not in data.columns:
            matching_cols = [
                col for col in data.columns
                if value.lower().strip() in col.lower().strip() or col.lower().strip() in value.lower().strip()
            ]
            if matching_cols:
                all_attrs_dict[key] = matching_cols[0]

    # 获取目标变量的实际列名
    if attr not in data.columns:
        matching_cols = [col for col in data.columns if attr.lower().strip() in col.lower().strip() or col.lower().strip() in attr.lower().strip()]
        if matching_cols:
            attr_col = matching_cols[0]
        else:
            attr_col = all_attrs_dict.get(attr, attr)
    else:
        attr_col = attr

    image_path = f'./Memory/visual/image/EPF/{data_name}/test/{data_name}_visualization_{number:03d}.png'
    meta_path = image_path.replace('.png', '.json')
    selected_covs: List[str] = []
    if os.path.exists(meta_path):
        try:
            with open(meta_path, 'r') as f:
                meta = json.load(f)
            covs = meta.get('covariates', [])
            if isinstance(covs, list) and len(covs) > 0:
                selected_covs = [
                    k for k in covs
                    if isinstance(k, str) and k != 'OT' and k != original_attr
                ][:2]
        except Exception:
            selected_covs = []
    if not selected_covs:
        fallback = [
            k for k in ['Grid load forecast', 'Wind power forecast']
            if k in data.columns and k != original_attr
        ]
        selected_covs = fallback[:2] if fallback else []

    covariates = {k: all_attrs_dict.get(k, k) for k in selected_covs if all_attrs_dict.get(k, k) in data.columns}

    # 构建包含目标变量和协变量的完整数据框
    data_full = pd.DataFrame(data['date'].values, columns=['date'])
    if attr_col in data.columns:
        data_full[original_attr] = data[attr_col].values

    data_test_full = pd.DataFrame(data_test['date'].values, columns=['date'])
    if attr_col in data_test.columns:
        data_test_full[original_attr] = data_test[attr_col].values

    # 添加协变量（使用原始名称作为列名，便于理解）
    for cov_key, cov_col in covariates.items():
        data_full[cov_key] = data[cov_col].values
        data_test_full[cov_key] = data_test[cov_col].values

    print(f"Target variable: {original_attr} (column: {attr_col})")
    print(f"Covariates: {list(covariates.keys())}")
    print(f"Data columns in output: {list(data_full.columns)}")

    # 滑动窗口设置：每次滑动24个时间步
    slide_window = 24
    data_lookback_test = []
    data_lookback = []
    max_samples = (len(data_full) - look_back) // slide_window + 1
    max_test_samples = (len(data_test_full) - look_back) // slide_window + 1
    for i in range(min(30, max_test_samples)):
        start_idx_i = i * slide_window
        end_idx_i = start_idx_i + look_back
        if end_idx_i <= len(data_test_full):
            data_lookback_test.append(data_test_full.iloc[start_idx_i:end_idx_i])

    for i in range(max_samples):
        start_idx_i = i * slide_window
        end_idx_i = start_idx_i + look_back
        if end_idx_i <= len(data_full):
            data_lookback.append(data_full.iloc[start_idx_i:end_idx_i])

    current_start_idx = number * slide_window
    current_end_idx = current_start_idx + look_back

    if number >= len(data_lookback_test):
        raise IndexError(
            f"Sample index {number} is out of range for test windows (size={len(data_lookback_test)})."
        )

    target_data = pd.DataFrame({
        'date': data_lookback_test[number]['date'],
        original_attr: data_lookback_test[number][original_attr]
    })

    # 准备历史样例数据 - 从Memory中加载训练集结果
    historical_examples = []

    # 构建协变量数据框（如果有协变量）
    covariate_data = None
    if covariates:
        cov_cols = ['date'] + list(covariates.keys())
        covariate_data = data_lookback_test[number][cov_cols].copy()

    # 提取未来的协变量数据
    future_covariate_data = None
    if covariates and current_end_idx + pred_window <= len(data_test_full):
        future_start_idx = current_end_idx
        future_end_idx = current_end_idx + pred_window
        future_cov_cols = ['date'] + list(covariates.keys())
        future_covariate_data = data_test_full.iloc[future_start_idx:future_end_idx][future_cov_cols].copy()

    vision_analysis = None
    if _vision_analysis:
        vision_path_candidates = [
            f'Memory/visual/analysis/EPF/{data_name}/test/result_{attr}_{data_name}_{look_back}_{pred_window}_{number}.json',
        ]
        if os.getenv("MEMCAST_ALLOW_MEMORY_VISUAL_FALLBACK", "0") == "1":
            vision_path_candidates.append(
                f'Memory/visual/analysis/EPF/{data_name}/memory/result_{attr}_{data_name}_{look_back}_{pred_window}_{number}.json'
            )
        chosen_vision_path = next((path for path in vision_path_candidates if os.path.exists(path)), vision_path_candidates[0])
        if os.path.exists(chosen_vision_path):
            try:
                with open(chosen_vision_path, 'r') as f:
                    vision_results = json.load(f)
                    if vision_results and len(vision_results) > 0:
                        vision_answer_str = vision_results[0].get('answer', '')
                        if vision_answer_str:
                            vision_analysis = json.loads(vision_answer_str)
                            print(f"Loaded vision analysis: {list(vision_analysis.keys())}")
            except Exception as e:
                print(f"Warning: Could not load vision analysis from {chosen_vision_path}: {e}")
                vision_analysis = None
        else:
            print(f"Vision analysis file not found: {chosen_vision_path}")

    entry_map = {}
    meta_path = os.path.join("Memory", "cases", "EPF", "vector_db", data_name, f"db_{attr}_{look_back}_{pred_window}.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            entries = meta.get("entries", []) if isinstance(meta, dict) else []
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                summary_file = entry.get("summary_file")
                if not summary_file or not os.path.exists(summary_file):
                    continue
                sample_id = entry.get("id", "")
                try:
                    entry_index = int(str(sample_id).split(":")[-1])
                except Exception:
                    continue
                entry_map[entry_index] = entry
        except Exception:
            entry_map = {}

    max_hist = min(saved_number, len(data_lookback))
    for example_index in range(max_hist):
        try:
            if example_index not in entry_map:
                continue
            entry = entry_map[example_index]
            example_data = data_lookback[example_index]
            target_col_for_example = original_attr if original_attr in example_data.columns else attr

            if len(example_data) == 0 or example_data[target_col_for_example].isna().all():
                continue

            gt_start = example_index * slide_window + look_back
            gt_end = gt_start + pred_window
            if gt_end > len(data_full):
                continue

            gt_df = data_full.iloc[gt_start:gt_end][['date', original_attr]]
            if len(gt_df) != pred_window or gt_df[original_attr].isna().any():
                continue

            cols_to_include = ['date', target_col_for_example]
            for cov_key in covariates.keys():
                if cov_key in example_data.columns:
                    cols_to_include.append(cov_key)
            example_data_for_prompt = example_data[cols_to_include]

            gt_cols_to_include = ['date', original_attr]
            for cov_key in covariates.keys():
                if cov_key in data_full.columns:
                    gt_cols_to_include.append(cov_key)
            gt_df_for_prompt = data_full.iloc[gt_start:gt_end][gt_cols_to_include]

            historical_examples.append({
                'data': example_data[target_col_for_example].values,
                'data_string': example_data_for_prompt.to_string(index=False),
                'ground_truth': gt_df_for_prompt.to_string(index=False),
                'index': example_index,
                'summary_file': entry.get("summary_file"),
                'confidence': entry.get("confidence", 0)
            })
        except Exception as e:
            print(f"Error processing data for index {example_index}: {e}")
            continue

    print(f"Loaded {len(historical_examples)} historical examples (index < {saved_number})")
    try:
        sample_count = min(30, len(historical_examples))
        if debug:
            print(f"[DEBUG] sample_count: {sample_count}")
        for i in range(sample_count):
            ex = historical_examples[i]
            vals = ex['data']
            feats = base_mod.extract_time_series_features(vals)
            head_vals = vals[:10]
            if debug:
                print(f"[DEBUG] hist idx={ex['index']} len={len(vals)} head={head_vals}")
                print(f"[DEBUG] features: {feats}")
    except Exception as e:
        if debug:
            print(f"[DEBUG] error printing historical samples: {e}")

    try:
        current_data = target_data
        current_values = current_data[attr].values
        if len(current_data) == 0 or current_data[attr].isna().all():
            print(f"Error: Invalid current data for index {number}")
            return
        print(f"Current data shape: {current_data.shape}, values range: [{current_values.min():.3f}, {current_values.max():.3f}]")
    except Exception as e:
        print(f"Error loading current data: {e}")
        return

    print("Step 1: Retrieving similar examples...")
    print("Method 1: Cosine Similarity")
    similar_examples_cosine = base_mod.retrieve_similar_examples(current_values, historical_examples, top_k=num_similar_examples)
    reranked_examples_cosine = similar_examples_cosine[:num_few_shot_examples]
    print(f"Found {len(similar_examples_cosine)} similar examples (Cosine)")

    print("Method 2: DTW")
    similar_examples_dtw = base_mod.retrieve_similar_examples_dtw(current_values, historical_examples, top_k=num_similar_examples)
    reranked_examples_dtw = similar_examples_dtw[:num_few_shot_examples]
    print(f"Found {len(similar_examples_dtw)} similar examples (DTW)")

    print("Cosine Examples Indices:", [ex['index'] for ex in reranked_examples_cosine])
    print("DTW Examples Indices:", [ex['index'] for ex in reranked_examples_dtw])

    base_prompt = _build_base_prompt_without_covariates(
        data_name=data_name,
        original_attr=original_attr,
        target_data=target_data,
        look_back=look_back,
        pred_window=pred_window,
        vision_analysis=vision_analysis,
    )

    print("Step 3: Running fixed-order reasoning with 4 rounds...")
    temps = [0.4 ,0.6, 0.8]
    methods = [
        ('cosine', reranked_examples_cosine),
        ('dtw', reranked_examples_dtw)
    ]

    answer = []
    os.makedirs(result_dir_uq, exist_ok=True)
    result_file_uq = f'{result_dir_uq}/result_{attr}_{data_name}_{look_back}_{pred_window}_{saved_number}.json'

    existing_pairs = set()
    if os.path.exists(result_file_uq):
        try:
            with open(result_file_uq, 'r') as f:
                answer = json.load(f)
        except Exception as e:
            print(f"Warning: Failed to load existing result file: {e}")
            answer = []
    answer = [item for item in answer if item.get('method') != 'ensemble']
    for item in answer:
        method = item.get('method')
        temp = item.get('temperature')
        if method is None or temp is None:
            continue
        existing_pairs.add((str(method), float(temp)))

    trajectory_count = len(existing_pairs)
    all_predictions = []
    for item in answer:
        pred_values = item.get('parsed_prediction')
        if isinstance(pred_values, list) and len(pred_values) > 0:
            all_predictions.append(pred_values)

    covariate_block = _build_covariate_stage_block(
        original_attr=original_attr,
        covariates=covariates,
        covariate_data=covariate_data,
        future_covariate_data=future_covariate_data,
        vision_analysis=vision_analysis,
        look_back=look_back,
        pred_window=pred_window,
    )

    for method_name, examples in methods:
        print(f"Constructing prompt for method: {method_name}")
        few_shot_prompt = base_mod.construct_few_shot_prompt(
            base_prompt,
            examples,
            num_examples=num_few_shot_examples,
            use_summary=use_summary,
            attr=attr,
            data_name=data_name,
            look_back=look_back,
            pred_window=pred_window,
        )
        fixed_order_evidence_payload = _build_fixed_order_evidence_payload(
            domain="EPF",
            data_name=data_name,
            attr=attr,
            look_back=look_back,
            pred_window=pred_window,
            current_values=current_values,
            retrieved_examples=examples,
            covariate_block=covariate_block,
        )
        fixed_order_evidence_block = fixed_order_evidence_payload.get("block", "")
        few_shot_prompt += fixed_order_evidence_block

        prompt_dir = f'Memory/predictions/EPF/prompt/{data_name}'
        os.makedirs(prompt_dir, exist_ok=True)
        with open(f'{prompt_dir}/prompt_{attr}_{data_name}_{look_back}_{pred_window}_{saved_number}_{method_name}.txt', 'w') as f:
            f.write(few_shot_prompt)
            f.write("\n\n### Fixed-Order Evidence Plan\n")
            f.write(fixed_order_evidence_block)

        for temp in temps:
            if (str(method_name), float(temp)) in existing_pairs:
                print(f"Skip existing method={method_name}, temp={temp}")
                continue
            trajectory_count += 1
            print(f"Trajectory {trajectory_count}/4: Method={method_name}, Temp={temp}")

            model = deepseek_api_output(api_key=api_key, temperature=temp, top_p=top_p)
            reasoning, result, fixed_order_reasoning_rounds = _run_fixed_order_reasoning_rounds(
                model=model,
                base_prompt=few_shot_prompt,
                evidence_payload=fixed_order_evidence_payload,
                pred_window=pred_window,
            )

            pred_values = base_mod.get_result(result)
            if len(pred_values) > 0:
                all_predictions.append(pred_values)

            answer.append({
                'index': trajectory_count - 1,
                'method': method_name,
                'temperature': temp,
                'reasoning': reasoning,
                'answer': result,
                'parsed_prediction': pred_values,
                'fixed_order_reasoning_rounds': fixed_order_reasoning_rounds,
                'similar_examples_used': [
                    {
                        'index': ex['index'],
                        'similarity': ex['similarity']
                    } for ex in examples
                ]
            })

    with open(result_file_uq, 'w') as f:
        json.dump(answer, f, indent=4)
    print(f"Saved trajectories to {result_file_uq}")

    print("Step 4: Analyzing memory reasoning and updating dynamic memory...")
    infer_similar_ids = []
    for ex in reranked_examples_cosine[:num_few_shot_examples]:
        idx = ex.get("index")
        if isinstance(idx, int):
            infer_similar_ids.append(f"{data_name}:{attr}:{look_back}:{pred_window}:{idx}")
    try:
        analyze_memory_reasoning(
            data_name=data_name,
            attr=attr,
            look_back=look_back,
            pred_window=pred_window,
            number=number,
            output_dir=f"Memory/cases/summary/EPF/{data_name}",
            overwrite=True,
            distill_by_case=True,
            dedup_enable=True,
            vector_db_dir="Memory/cases/EPF/vector_db",
            infer_mode=True,
            infer_similar_ids_count=3,
            update_confidence=1,
        )
    except Exception as e:
        print(f"Warning: memory analysis failed: {e}")
