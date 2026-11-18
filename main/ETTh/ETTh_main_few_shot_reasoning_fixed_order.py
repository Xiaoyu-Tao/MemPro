import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
import json
import time
import os
import re
import random
import warnings
import shutil
import threading
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from utils.api_ouput import deepseek_api_output
from utils.api_ouput import gpt4_api_output
from utils.agentic_evidence import build_agentic_evidence_payload, build_reflection_evidence_payload
from utils.metrics import MSE, MAE
from main.ETTh.ETTh_main_summary import analyze_memory_reasoning

debug=0
REFLECT=0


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
        print("skip")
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

    return f"Small-model TimeXer reference forecast (pred.npy) for sample {sample_number}: [{formatted}]"
    



meaning_dict = {
    'HUFL': 'High Useful Load (high-frequency component of useful electrical load)',
    'HULL': 'High UnUseful Load (high-frequency component of non-useful electrical load)',
    'MUFL': 'Medium Useful Load (medium-frequency component of useful electrical load)',
    'MULL': 'Medium UnUseful Load (medium-frequency component of non-useful electrical load)',
    'LUFL': 'Low Useful Load (low-frequency component of useful electrical load)',
    'LULL': 'Low UnUseful Load (low-frequency component of non-useful electrical load)',
    'OT': 'Oil Temperature (transformer oil temperature, prediction target)',
    'tmax': 'Daily maximum temperature',
    'tmin': 'Daily minimum temperature'
}#ETT


# meaning_dict = {
#     'direct_radiation': 'Direct Radiation (incoming direct solar irradiance that may reflect clear-sky conditions, W/m²)',
#     'wind_direction_80m': 'Wind Direction at 80m (direction of the wind flow at turbine-relevant height, degrees)',
#     'wind_speed_80m': 'Wind Speed at 80m (wind speed at turbine-relevant height, primary driver of wind power generation, m/s)',
#     'temperature_2m': 'Air Temperature at 2m (near-surface ambient temperature that may influence air density and wind power output, °C)',
#     'relative_humidity_2m': 'Relative Humidity at 2m (near-surface moisture level that may indicate weather regime changes, %)',
#     'precipitation': 'Precipitation (rainfall amount associated with weather fronts and changing wind conditions, mm)',
#     'real_power': 'Real Power (observed windy power generation, prediction target, kW)'
# }#windy_power  

# meaning_dict = {
#     'direct_radiation': 'Direct Radiation (incoming direct solar irradiance, primary driver of photovoltaic generation, W/m²)',
#     'wind_direction_80m': 'Wind Direction at 80m (meteorological wind direction that may indicate changing weather systems, degrees)',
#     'wind_speed_80m': 'Wind Speed at 80m (upper-level wind speed that may affect cloud movement and panel cooling, m/s)',
#     'temperature_2m': 'Air Temperature at 2m (near-surface ambient temperature that can influence photovoltaic efficiency, °C)',
#     'relative_humidity_2m': 'Relative Humidity at 2m (near-surface moisture level that may relate to cloudiness or atmospheric attenuation, %)',
#     'precipitation': 'Precipitation (rainfall amount that may reduce solar irradiance and power output, mm)',
#     'OT': 'Real Power (observed sunny photovoltaic power generation, prediction target, kW)'
# }#sunny_power

# meaning_dict = {
#     'mean areal precipitation': 'Meteorological Variable: Mean areal precipitation',
#     'climatic potential evaporation': 'Meteorological Variable: Climatic potential evaporation',
#     'daily streamflow discharge': 'Streamflow Discharge (prediction target)'
# }#MOPEX


def extract_time_series_features(series):
    """
    提取时间序列特征用于相似性计算
    """
    # 检查输入数据是否有效
    if len(series) == 0:
        # 返回默认特征向量
        return np.array([0.0] * 12)
    
    features = []
    
    # 统计特征
    features.extend([
        np.mean(series),
        np.std(series) if len(series) > 1 else 0.0,
        np.min(series),
        np.max(series),
        np.median(series)
    ])
    
    # 趋势特征
    if len(series) > 1:
        try:
            trend_slope = np.polyfit(range(len(series)), series, 1)[0]
            features.append(trend_slope)
        except:
            features.append(0.0)
    else:
        features.append(0.0)
    
    # 周期性特征 (假设24小时周期)
    if len(series) >= 24:
        daily_std = []
        for i in range(0, len(series), 24):
            if i + 24 <= len(series):
                daily_std.append(np.std(series[i:i+24]))
        features.append(np.mean(daily_std) if daily_std else 0.0)
    else:
        features.append(0.0)
    
    # 自相关特征
    if len(series) > 1:
        try:
            lag1_corr = np.corrcoef(series[:-1], series[1:])[0, 1]
            features.append(lag1_corr if not np.isnan(lag1_corr) else 0.0)
        except:
            features.append(0.0)
    else:
        features.append(0.0)
    
    # 变化率特征
    if len(series) > 1:
        try:
            changes = np.diff(series)
            features.extend([
                np.mean(np.abs(changes)),
                np.std(changes) if len(changes) > 1 else 0.0
            ])
        except:
            features.extend([0.0, 0.0])
    else:
        features.extend([0.0, 0.0])
    
    return np.array(features)


def _summary_dir_for(data_name):
    return os.path.join("Memory", "cases", "ETTh", "summary_outputs", data_name)


def _summary_path(data_name, attr, look_back, pred_window, index):
    return os.path.join(
        _summary_dir_for(data_name),
        f"result_{attr}_{data_name}_{look_back}_{pred_window}_{index}.json"
    )


def _load_summary(data_name, attr, look_back, pred_window, index):
    path = _summary_path(data_name, attr, look_back, pred_window, index)
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def _build_distilled_block(item, case_type):
    parts = []
    if case_type == "good":
        experience = item.get("experience")
        success_insight = item.get("success_insight")
        if experience:
            parts.append(f"experience: {experience}")
        if success_insight:
            parts.append(f"success_insight: {success_insight}")
    else:
        failure_analysis = item.get("failure_analysis")
        preventative_rule = item.get("preventative_rule")
        if failure_analysis:
            parts.append(f"failure_analysis: {failure_analysis}")
        if preventative_rule:
            parts.append(f"preventative_rule: {preventative_rule}")
    meta_logic = item.get("meta_logic")
    if meta_logic is not None:
        meta_logic_str = json.dumps(meta_logic, ensure_ascii=False) if isinstance(meta_logic, dict) else str(meta_logic)
        parts.append(f"meta_logic: {meta_logic_str}")
    return "\n".join(parts).strip()


def _extract_distilled_blocks(summary):
    if not isinstance(summary, dict):
        return []
    blocks = []
    refined = summary.get("refined_distilled")
    if isinstance(refined, list) and refined:
        for item in refined[:3]:
            if not isinstance(item, dict):
                continue
            block = _build_distilled_block(item, "good")
            if block:
                blocks.append(block)
        if blocks:
            return blocks
    good_items = summary.get("good_cases_distilled") or []
    bad_items = summary.get("bad_cases_distilled") or []
    for case_type, case_items in [("good", good_items), ("bad", bad_items)]:
        if not case_items:
            continue
        case_entry = case_items[0] if isinstance(case_items, list) and case_items else None
        if not isinstance(case_entry, dict):
            continue
        distilled = case_entry.get("distilled")
        if not isinstance(distilled, list):
            continue
        for item in distilled[:3]:
            if not isinstance(item, dict):
                continue
            block = _build_distilled_block(item, case_type)
            if block:
                blocks.append(block)
    return blocks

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

        # One-line numeric sequence: 1.0, 2.0, ...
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

def _extract_forecast_lines(answer_text):
    """
    Extract forecast lines from the model answer.

    Returns:
        tuple[list[str] | None, str]: (lines, error_message)
    """
    if not answer_text or not answer_text.strip():
        return None, "Answer text is empty."

    # 优先匹配标准格式
    match = re.search(r"<answer>\s*```(.*?)```\s*</answer>", answer_text, re.DOTALL | re.IGNORECASE)

    # 若未匹配成功，再尝试宽松格式
    if not match:
        match = re.search(r"<answer>(.*?)</answer>", answer_text, re.DOTALL | re.IGNORECASE)

    if not match:
        return None, "Answer does not contain a recognizable <answer> ... </answer> block."


    # match = re.search(r"<answer>\s*```(.*?)```\s*</answer>", answer_text, re.DOTALL | re.IGNORECASE)
    # if not match:
    #     return None, "Answer does not follow the required <answer> ```...``` </answer> format."

    block = match.group(1).strip()
    if not block:
        return None, "Forecast block inside triple backticks is empty."

    raw_lines = [line.strip() for line in block.splitlines() if line.strip()]
    if not raw_lines:
        return None, "Forecast block does not contain any data lines."

    lines = [line for line in raw_lines if re.search(r'\d', line)]
    if not lines:
        return None, "Forecast block contains no timestamp/value rows after removing headers."

    return lines, ""


def _quick_quality_check(answer_text, pred_window, historical_values, volatility_ratio_threshold=1.3):
    """
    Perform fast quality checks on the model answer.

    Returns:
        tuple[bool, str, list[dict], dict]: (passed, feedback, parsed_forecast, metrics)
    """
    lines, error = _extract_forecast_lines(answer_text)
    if lines is None:
        return False, error, [], {}

    issues = []
    parsed = []

    if len(lines) < pred_window:
        issues.append(f"Forecast contains only {len(lines)} lines; requires at least {pred_window}.")

    extra_lines = max(0, len(lines) - pred_window)
    lines_to_process = lines[:pred_window]

    timestamps = set()

    for idx, line in enumerate(lines_to_process, start=1):
        if ',' in line:
            parts = line.split(',', 1)
            if len(parts) != 2:
                issues.append(f"Line {idx} is not in 'timestamp, value' format: '{line}'.")
                continue
            timestamp, value_str = parts[0].strip(), parts[1].strip()
        else:
            parts = line.rsplit(' ', 1)
            if len(parts) != 2:
                issues.append(f"Line {idx} is not in 'timestamp value' format: '{line}'.")
                continue
            timestamp, value_str = parts[0].strip(), parts[1].strip()
        if not timestamp:
            issues.append(f"Line {idx} missing timestamp before the value.")

        # Attempt to parse numeric value
        try:
            value = float(value_str.replace(',', ''))
        except ValueError:
            issues.append(f"Line {idx} has a non-numeric value: '{value_str}'.")
            continue

        if timestamp in timestamps:
            issues.append(f"Duplicate timestamp detected: '{timestamp}'.")
        else:
            timestamps.add(timestamp)

        parsed.append({'timestamp': timestamp, 'value': value})

    forecast_values = [item['value'] for item in parsed]

    hist_series = pd.Series(historical_values).astype(float).dropna().to_numpy()
    if hist_series.size >= 2:
        historical_diff_std = float(np.nanstd(np.diff(hist_series)))
    else:
        historical_diff_std = 0.0

    if len(forecast_values) >= 2:
        forecast_diff_std = float(np.nanstd(np.diff(forecast_values)))
    else:
        forecast_diff_std = 0.0

    metrics = {
        'historical_diff_std': historical_diff_std,
        'forecast_diff_std': forecast_diff_std
    }
    if extra_lines:
        metrics['extra_forecast_lines'] = extra_lines

    boundary_threshold = None
    if hist_series.size > 0 and forecast_values:
        boundary_diff = abs(forecast_values[0] - hist_series[-1])
        metrics['boundary_jump'] = boundary_diff

        if historical_diff_std <= 1e-6:
            boundary_threshold = 1e-3
        else:
            boundary_threshold = historical_diff_std * volatility_ratio_threshold

        metrics['boundary_jump_limit'] = boundary_threshold
        if boundary_diff > boundary_threshold:
            issues.append(
                (
                    "Boundary jump too large: |forecast[0] - history[-1]| "
                    f"= {boundary_diff:.4f} (limit {boundary_threshold:.4f})."
                )
            )

    if hist_series.size > 0 and forecast_values:
        hist_min = float(np.nanmin(hist_series))
        hist_max = float(np.nanmax(hist_series))
        hist_mean = float(np.nanmean(hist_series))
        hist_value_std = float(np.nanstd(hist_series))

        if hist_value_std <= 1e-6:
            sigma = max(1e-3, abs(hist_max - hist_min) * 0.1)
        else:
            sigma = hist_value_std

        range_lower = hist_mean - 3.0 * sigma
        range_upper = hist_mean + 3.0 * sigma

        metrics['allowed_value_range'] = [range_lower, range_upper]
        metrics['historical_value_mean'] = hist_mean
        metrics['historical_value_std'] = hist_value_std

        out_of_range_indices = [
            idx for idx, value in enumerate(forecast_values, start=1)
            if value < range_lower or value > range_upper
        ]

        if out_of_range_indices:
            issues.append(
                (
                    "Forecast values out of acceptable range for indices "
                    f"{out_of_range_indices} (allowed [{range_lower:.4f}, {range_upper:.4f}])."
                )
            )

    if historical_diff_std <= 1e-6:
        if forecast_diff_std > 1e-3:
            issues.append(
                f"Forecast volatility too high: diff std {forecast_diff_std:.4f} while historical diff std is near zero."
            )
    else:
        allowed_std = historical_diff_std * volatility_ratio_threshold
        metrics['allowed_forecast_diff_std'] = allowed_std
        if forecast_diff_std > allowed_std:
            issues.append(
                (
                    "Forecast volatility too high: diff std "
                    f"{forecast_diff_std:.4f} vs historical {historical_diff_std:.4f} "
                    f"(limit {allowed_std:.4f})."
                )
            )

    if issues:
        feedback = "QC failed: " + "; ".join(issues)
        return False, feedback, parsed, metrics

    return True, "QC passed: forecast format and length look good.", parsed, metrics


def _run_with_reflection(model, prompt, pred_window, historical_values, reflection_evidence_builder=None):
    max_api_retries = int(os.getenv("MEMCAST_API_MAX_RETRIES", "2"))
    for attempt in range(1, max_api_retries + 1):
        try:
            reasoning, result = model(prompt)
            break
        except Exception as e:
            if _is_auth_error(e):
                raise RuntimeError(
                    "API authentication failed. Check OPENAI_API_KEY and OPENAI_BASE_URL."
                ) from e
            print(f"Error: {e}")
            reasoning = 'Error'
            result = 'Error'
            if attempt >= max_api_retries:
                raise
            time.sleep(1)

    if int(REFLECT) != 1:
        return reasoning, result

    passed, feedback, _, _ = _quick_quality_check(result, pred_window, historical_values)
    if passed:
        return reasoning, result

    evidence_block = ""
    if reflection_evidence_builder is not None:
        try:
            evidence_block = reflection_evidence_builder(feedback) or ""
        except Exception as exc:
            print(f"Warning: failed to build reflection evidence: {exc}")
            evidence_block = ""
    retry_prompt = prompt + evidence_block + _build_reflection_block(feedback)
    for attempt in range(1, max_api_retries + 1):
        try:
            retry_reasoning, retry_result = model(retry_prompt)
            return retry_reasoning, retry_result
        except Exception as e:
            if _is_auth_error(e):
                raise RuntimeError(
                    "API authentication failed during reflection. Check OPENAI_API_KEY and OPENAI_BASE_URL."
                ) from e
            print(f"Error: {e}")
            retry_reasoning = 'Error'
            retry_result = 'Error'
            if attempt >= max_api_retries:
                raise
            time.sleep(1)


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


def _format_agentic_step(step):
    evidence = step.get("refined_evidence") or []
    lines = [
        f"Stage: {step.get('stage')}",
        f"Query type: {step.get('evidence_type')}",
        f"Intermediate uncertainty: {step.get('intermediate_uncertainty')}",
        f"Evidence query: {step.get('evidence_query')}",
        "Retrieved evidence:",
    ]
    for idx, item in enumerate(evidence, start=1):
        lines.append(f"{idx}. {item}")
    lines.append(f"Intermediate judgment to apply: {step.get('intermediate_judgment')}")
    return "\n".join(lines)


def _merge_agentic_steps(round_num, stage, query_type, steps):
    evidence_query = []
    retrieved_evidence = []
    uncertainty = []
    judgments = []
    for step in steps:
        if step.get("evidence_query"):
            evidence_query.append(step.get("evidence_query"))
        retrieved_evidence.extend(step.get("refined_evidence") or [])
        if step.get("intermediate_uncertainty"):
            uncertainty.append(step.get("intermediate_uncertainty"))
        if step.get("intermediate_judgment"):
            judgments.append(step.get("intermediate_judgment"))
    return {
        "round": round_num,
        "stage": stage,
        "query_type": query_type,
        "evidence_query": " | ".join(evidence_query),
        "retrieved_evidence": retrieved_evidence,
        "intermediate_uncertainty": " | ".join(uncertainty),
        "intermediate_judgment": " | ".join(judgments),
    }


def _build_agentic_rounds(evidence_payload):
    steps = evidence_payload.get("steps") or []
    pattern_steps = [s for s in steps if s.get("evidence_type") == "pattern"]
    wisdom_failure_steps = [
        s for s in steps if s.get("evidence_type") in {"wisdom", "failure"}
    ]
    law_steps = [s for s in steps if s.get("evidence_type") == "law"]
    return [
        _merge_agentic_steps(1, "diagnose_pattern", "pattern", pattern_steps),
        _merge_agentic_steps(2, "form_hypothesis_and_detect_risk", "wisdom_failure", wisdom_failure_steps),
        _merge_agentic_steps(3, "verify_constraints", "law", law_steps),
    ]


def _round_reasoning_text(reasoning, response):
    parts = []
    if reasoning and reasoning != "Error":
        parts.append(str(reasoning).strip())
    if response and response != "Error":
        parts.append(str(response).strip())
    return "\n".join(p for p in parts if p).strip() or "Error"


def _build_round_prompt(base_prompt, round_info, previous_rounds, pred_window, final_round=False):
    previous_text = ""
    if previous_rounds:
        previous_text = "\n\n### Previous Agentic Reasoning Rounds\n"
        for item in previous_rounds:
            previous_text += (
                f"Round {item['round']} ({item['stage']}):\n"
                f"{item.get('reasoning', '')}\n\n"
            )

    evidence_lines = [
        f"Stage: {round_info['stage']}",
        f"Query type: {round_info['query_type']}",
        f"Evidence query: {round_info.get('evidence_query', '')}",
        f"Intermediate uncertainty: {round_info.get('intermediate_uncertainty', '')}",
        "Retrieved evidence:",
    ]
    for idx, item in enumerate(round_info.get("retrieved_evidence") or [], start=1):
        evidence_lines.append(f"{idx}. {item}")
    evidence_lines.append(f"Intermediate judgment to apply: {round_info.get('intermediate_judgment', '')}")
    evidence_block = "\n".join(evidence_lines)

    if final_round:
        instruction = f"""
### Agentic Reasoning Round {round_info['round']}: {round_info['stage']}
Use this final constraint evidence together with the previous rounds to produce the final forecast.
Now the final-answer instruction in the base task applies.
First write a concise reasoning update for this round. Then output the final forecast.
The final <answer> block must contain exactly {pred_window} numeric forecast values.
Do not output fewer or more than {pred_window} values.
"""
    else:
        instruction = f"""
### Agentic Reasoning Round {round_info['round']}: {round_info['stage']}
Use only this round's retrieved evidence and the historical examples to update the intermediate reasoning.
This round instruction overrides any final-answer instruction in the base task.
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


def _run_agentic_reasoning_rounds(model, base_prompt, evidence_payload, pred_window):
    round_infos = _build_agentic_rounds(evidence_payload)
    completed_rounds = []
    final_reasoning = "Error"
    final_answer = "Error"
    for round_info in round_infos:
        final_round = round_info["round"] == len(round_infos)
        round_prompt = _build_round_prompt(
            base_prompt=base_prompt,
            round_info=round_info,
            previous_rounds=completed_rounds,
            pred_window=pred_window,
            final_round=final_round,
        )
        reasoning, response = _call_model_with_retries(
            model,
            round_prompt,
            context=f"agentic round {round_info['round']} ({round_info['stage']})",
        )
        round_record = dict(round_info)
        round_record["reasoning"] = _round_reasoning_text(reasoning, response)
        round_record["model_reasoning"] = reasoning
        round_record["model_response"] = response
        completed_rounds.append(round_record)
        if final_round:
            final_reasoning = reasoning
            final_answer = response
    combined_reasoning = "\n\n".join(
        f"Round {item['round']} - {item['stage']}:\n{item.get('reasoning', '')}"
        for item in completed_rounds
    )
    return combined_reasoning or final_reasoning, final_answer, completed_rounds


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


def _build_base_prompt_without_covariates(
    data_name: str,
    original_attr: str,
    target_data: pd.DataFrame,
    look_back: int,
    pred_window: int,
    vision_analysis: Optional[Dict[str, Any]],
) -> str:
    prompt = "You are an expert in time series forecasting.\n"
    prompt += ' The dataset is ETTh1 (Electricity Transformer Temperature Hourly) and contains hourly records of transformer oil temperature (target) and load-related covariates.'
    prompt += f'\n\n**Target Variable to Forecast:**\n'
    prompt += f'Here is the historical data of {meaning_dict.get(original_attr, original_attr)} (the variable you need to forecast) for the past {look_back} recorded hours:\n'
    prompt += target_data.to_string(index=False)
    prompt += "\n\n**Statistical Summary (Feature Extraction):**\n"
    prompt += _format_feature_stats(f"Target {original_attr}", target_data[original_attr].values)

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
        if 'correlation_with_covariates' in vision_analysis:
            prompt += f'- **Correlation with Covariates**: {vision_analysis["correlation_with_covariates"]}\n'
        if 'future_covariates' in vision_analysis:
            prompt += f'- **Future Covariates Analysis**: {vision_analysis["future_covariates"]}\n'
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
        cov_meanings_list.append(f"{cov_key}: {meaning_dict.get(cov_key, cov_key)}")
    block += "I also provide the following covariates (auxiliary variables) that may help with forecasting. "
    block += "These covariates represent different frequency components of electrical load and may relate to oil temperature dynamics:\n"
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
            block += "\n" + _format_feature_stats(f"Covariate {cov_key} (past)", covariate_data[cov_key].values)
    if future_covariate_data is not None:
        for cov_key in covariates.keys():
            if cov_key in future_covariate_data.columns:
                block += "\n" + _format_feature_stats(f"Covariate {cov_key} (future)", future_covariate_data[cov_key].values)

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
    values = _finite_array(current_values)
    evidence: List[str] = [_stage_context_message(stage, diagnostics)]
    sample_number = _get_fixed_order_sample_number()
    pred_text = _small_model_pred_reference_text(data_name, sample_number) if stage == "historypattern" else ""
    if pred_text:
        evidence.append(pred_text)

    for query_type in _stage_memory_query_types(stage):
        if query_type == "law":
            evidence.extend(_law_evidence(values, verifier_feedback))
            continue

        for item in examples[: max(top_k * 2, top_k)]:
            ex = item.get("example", item) if isinstance(item, dict) else {}
            if not isinstance(ex, dict):
                continue
            idx = ex.get("index")
            summary = _load_summary(data_name, attr, look_back, pred_window, idx)
            pattern = _load_pattern(domain, data_name, attr, look_back, pred_window, idx)

            if query_type == "pattern":
                if pattern:
                    evidence.append(f"pattern from case {idx}: {pattern}")
                if isinstance(summary, dict):
                    evidence.extend(_summary_to_evidence(summary, "pattern", idx))

            elif query_type == "wisdom" and isinstance(summary, dict):
                evidence.extend(_summary_to_evidence(summary, "wisdom", idx))

            if len(_dedup(evidence)) >= max(top_k * 2, 6):
                break

    return _dedup(evidence)[: max(top_k * 2, 6)]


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
    values = _finite_array(current_values)
    diagnostics = _diagnose(values)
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
        "retrieved_examples": _compact_retrieved_examples(retrieved_examples),
        "verifier_feedback": verifier_feedback,
        "covariate_block": covariate_block,
        "current_values": list(values.tolist()) if values.size else [],
        "data_name": data_name,
        "attr": attr,
        "look_back": look_back,
        "pred_window": pred_window,
        "top_k": top_k,
        "max_rounds": 4,
    }


def _run_fixed_order_reasoning_rounds(model, base_prompt, evidence_payload, pred_window):
    stages = ("historypattern", "covariates", "wisdom", "law")
    diagnostics = evidence_payload.get("diagnostics") or {}
    current_values = evidence_payload.get("current_values") or []
    retrieved_examples = evidence_payload.get("retrieved_examples") or []
    verifier_feedback = evidence_payload.get("verifier_feedback")
    completed_rounds: List[Dict[str, Any]] = []
    final_reasoning = "Error"
    final_answer = "Error"

    for round_idx, stage in enumerate(stages, start=1):
        finalize_requested = round_idx == len(stages)
        retrieved_evidence = _retrieve_stage_evidence(
            domain="ETTh",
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
            reasoning, response = _call_model_with_retries(
                model,
                round_prompt,
                context=f"fixed-order final round {round_idx} ({stage})",
            )
        else:
            reasoning, response = _call_model_with_retries(
                model,
                round_prompt,
                context=f"fixed-order round {round_idx} ({stage})",
            )

        round_pred_values = get_result(response)
        round_retry_reason = None
        round_fallback_reason = None
        if finalize_requested:
            reasoning_text = _round_reasoning_text(reasoning, response)
            if len(round_pred_values) < pred_window:
                retry_feedback = (
                    f"Final answer incomplete: extracted {len(round_pred_values)}/{pred_window} numeric forecast values."
                )
                retry_prompt = _build_final_answer_retry_prompt(round_prompt, pred_window, retry_feedback)
                retry_reasoning, retry_response = _call_model_with_retries(
                    model,
                    retry_prompt,
                    context=f"fixed-order final retry round {round_idx} ({stage})",
                )
                retry_pred_values = get_result(retry_response)
                retry_reasoning_text = _round_reasoning_text(retry_reasoning, retry_response)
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
                        reasoning_text += "\n\n" + fallback_note
                    else:
                        reasoning_text = f"Retry attempted: {round_retry_reason}\n\n{fallback_note}"
        else:
            reasoning_text = _round_reasoning_text(reasoning, response)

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


def _is_auth_error(exc):
    text = str(exc).lower()
    return "401" in text or "invalid token" in text or "authentication" in text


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
    # 提取当前数据的特征
    current_features = extract_time_series_features(current_data)
    
    # 提取历史样例的特征
    historical_features = []
    for example in valid_examples:
        features = extract_time_series_features(example['data'])
        historical_features.append(features)
    
    historical_features = np.array(historical_features)
    
    # 标准化特征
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
    
    # 计算余弦相似度
    similarities = cosine_similarity(current_features_scaled, historical_features_scaled)[0]
    if debug:
        print(f"[DEBUG] similarities: {similarities}")
    
    # 获取最相似的top_k个样例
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
            dtw_matrix[i, j] = cost + min(dtw_matrix[i - 1, j],    # insertion
                                          dtw_matrix[i, j - 1],    # deletion
                                          dtw_matrix[i - 1, j - 1]) # match
    return dtw_matrix[n, m]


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
        # 计算DTW距离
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
            'similarity': dtw_score, # exp(-dist)，距离越小分数越接近1
            'confidence': confidence,
            'combined_score': combined_score,
            'distance': dist,
            'index': example.get('index', idx)
        })
    
    distances.sort(key=lambda x: x['combined_score'], reverse=True)
    
    # 获取top_k
    similar_examples = distances[:top_k]
    
    return similar_examples



def evaluate_prediction_quality(predicted, actual):
    """
    评估预测质量，返回质量分数
    """
    if len(predicted) == 0 or len(actual) == 0:
        return 0.0
    
    # 确保长度一致
    min_len = min(len(predicted), len(actual))
    predicted = predicted[:min_len]
    actual = actual[:min_len]
    
    # 计算多个指标
    mae = MAE(predicted, actual)
    mse = MSE(predicted, actual)
    rmse = np.sqrt(mse)
    
    # 计算MAPE (避免除零)
    mape = 0.0
    if np.mean(np.abs(actual)) > 1e-8:
        mape = np.mean(np.abs((actual - predicted) / actual)) * 100
    
    # 综合质量分数 (越小越好，转换为越大越好)
    # 使用倒数并归一化
    quality_score = 1.0 / (1.0 + mae + rmse * 0.1 + mape * 0.01)
    
    return quality_score


def evaluate_reasoning_quality(reasoning_text):
    """
    评估推理质量，基于推理文本的特征
    """
    if not reasoning_text or reasoning_text == 'Error':
        return 0.0
    
    quality_score = 0.0
    
    # 推理长度 (适中的长度更好)
    reasoning_length = len(reasoning_text)
    if 100 <= reasoning_length <= 2000:
        quality_score += 0.3
    elif reasoning_length > 2000:
        quality_score += 0.2
    
    # 关键词检测
    reasoning_lower = reasoning_text.lower()
    quality_keywords = ['step', 'analyze', 'trend', 'pattern', 'forecast', 'reasoning', 'consider']
    keyword_count = sum(1 for keyword in quality_keywords if keyword in reasoning_lower)
    quality_score += min(keyword_count * 0.1, 0.4)
    
    # 结构化程度 (包含数字步骤)
    step_pattern = r'\d+\.|step \d+|first|second|third|finally'
    step_matches = len(re.findall(step_pattern, reasoning_lower))
    quality_score += min(step_matches * 0.05, 0.3)
    
    return min(quality_score, 1.0)


def rerank_examples_by_quality(similar_examples):
    """
    根据预测质量和推理质量对检索到的样例进行重新排序
    使用Memory中存储的训练集结果
    """
    reranked_examples = []
    
    for example_info in similar_examples:
        similarity = example_info['similarity']
        example = example_info['example']
        
        # 从Memory中获取推理结果
        forecast_string = example.get('forecast_string', '')
        reasoning_string = example.get('reasoning_string', '')
        
        # 评估预测质量
        predicted = get_result(forecast_string)
        # 基于预测结果的完整性评估质量
        predicted_quality = 0.8 if len(predicted) == 96 else 0.3  # 假设pred_window=96
        
        # 评估推理质量
        reasoning_quality = evaluate_reasoning_quality(reasoning_string)
        
        # 评估预测结果的合理性 (基于数值范围等)
        prediction_reasonableness = evaluate_prediction_reasonableness(predicted)
        
        if debug:
            print(f"[DEBUG] Example idx={example.get('index', -1)} similarity={similarity:.6f}")
            print(f"[DEBUG] forecast_string_present={bool(forecast_string.strip())} predicted_len={len(predicted)} predicted_quality={predicted_quality:.3f}")
            print(f"[DEBUG] reasoning_len={len(reasoning_string)} reasoning_quality={reasoning_quality:.3f}")
        if len(predicted) > 0:
            min_val = min(predicted)
            max_val = max(predicted)
            diffs = [abs(predicted[i] - predicted[i-1]) for i in range(1, len(predicted))]
            avg_diff = sum(diffs)/len(diffs) if diffs else 0.0
            unique_ratio = len(set(predicted)) / len(predicted)
            if debug:
                print(f"[DEBUG] prediction stats: range=[{min_val:.3f},{max_val:.3f}] avg_diff={avg_diff:.3f} unique_ratio={unique_ratio:.3f} reasonableness={prediction_reasonableness:.3f}")
        else:
            if debug:
                print("[DEBUG] prediction stats: empty predicted")
        
        # 综合质量分数
        overall_quality = (similarity * 0.3 + 
                          predicted_quality * 0.3 + 
                          reasoning_quality * 0.2 + 
                          prediction_reasonableness * 0.2)
        
        reranked_examples.append({
            'example': example,
            'similarity': similarity,
            'predicted_quality': predicted_quality,
            'reasoning_quality': reasoning_quality,
            'prediction_reasonableness': prediction_reasonableness,
            'overall_quality': overall_quality,
            'index': example.get('index', -1)
        })
    
    # 按综合质量分数排序
    reranked_examples.sort(key=lambda x: x['overall_quality'], reverse=True)
    
    return reranked_examples


def evaluate_prediction_reasonableness(predicted_values):
    """
    评估预测结果的合理性
    """
    if len(predicted_values) == 0:
        return 0.0
    
    # 检查数值范围是否合理
    min_val = min(predicted_values)
    max_val = max(predicted_values)
    
    # 检查是否有异常值 (超出合理范围)
    reasonable_range = True
    if min_val < -50 or max_val > 50:  # 根据数据特征调整范围
        reasonable_range = False
    
    # 检查数值变化是否平滑
    smoothness_score = 0.0
    if len(predicted_values) > 1:
        diffs = [abs(predicted_values[i] - predicted_values[i-1]) for i in range(1, len(predicted_values))]
        avg_diff = sum(diffs) / len(diffs)
        # 如果平均变化幅度合理，给予高分
        if 0.1 <= avg_diff <= 5.0:
            smoothness_score = 0.8
        elif avg_diff <= 10.0:
            smoothness_score = 0.5
        else:
            smoothness_score = 0.2
    
    # 检查是否有重复值过多 (可能表示模型没有真正学习)
    unique_ratio = len(set(predicted_values)) / len(predicted_values)
    diversity_score = unique_ratio
    
    # 综合评分
    final_score = 0.0
    if reasonable_range:
        final_score += 0.4
    final_score += smoothness_score * 0.3
    final_score += diversity_score * 0.3
    
    return min(final_score, 1.0)


def construct_few_shot_prompt(base_prompt, reranked_examples, num_examples=3,use_summary=False,attr=None,data_name=None,look_back=None,pred_window=None):
    """
    构造few-shot提示，包含输入数据、推理过程和预测结果
    """
    few_shot_examples = []
    
    for i, example_info in enumerate(reranked_examples[:num_examples]):
        example = example_info['example']
        
        # 构造示例提示
        # example_prompt = f"Example {i+1} (Quality Score: {example_info['overall_quality']:.3f}):\n"
        example_prompt = f"Example {i+1}\n"
        # example_prompt += f"Input data (past {look_back} time points):\n"
        # example_prompt += example['data_string']
        # example_prompt += f"\nGround Truth (future {pred_window} time points):\n"
        # example_prompt += example['ground_truth']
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

                # data_pattern 在 distillation 时被单独保存到 pattern 文件，summary JSON 中不含该字段
                # 若 summary JSON 中未能提取到，回退到 pattern 文件
                if not data_pattern and data_name and attr and look_back is not None and pred_window is not None:
                    _pattern_path = os.path.join(
                        "Memory", "pattern", "ETTh", data_name,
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
            # 从 pattern 文件加载 data_pattern
            if data_name and attr and look_back is not None and pred_window is not None:
                _pattern_path = os.path.join(
                    "Memory", "pattern", "ETTh", data_name,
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
            # 如果有推理过程，添加推理过程
            if example.get('reasoning_string', '').strip() and example.get('reasoning_string', '') != 'Error':
                example_prompt += f"\nReasoning process:\n{example['reasoning_string'][:500]}..."  # 限制长度
                if len(example.get('reasoning_string', '')) > 500:
                    example_prompt += "\n[Reasoning continues...]"
        
        # 添加预测结果
        if example.get('forecast_string', '').strip():
            example_prompt += f"\nForecast result:\n{example['forecast_string']}"
        
        example_prompt += "\n" + "="*60 + "\n"
        
        few_shot_examples.append(example_prompt)
    
    # 构造完整的few-shot提示
    few_shot_prompt = "Here are some similar examples from the training set to help you understand the task:\n\n"
    few_shot_prompt += "\n".join(few_shot_examples)
    # few_shot_prompt += (  
    #     "\n\nBefore forecasting, perform a brief meta-analysis using the similar examples above:\n"
    #     "1) For each example, analyze the future ground-truth trajectory and decide whether a change point occurs (Yes/No).\n"
    #     "2) Classify the example's current regime as one of: stable / trending / post-shock recovery.\n"
    #     "3) For the next pred_len (forecast horizon), judge which outcome is more likely: mean reversion / continued drawdown / slow recovery.\n"
    #     "4) Then analyze the current window and infer the most likely regime and trend direction for the next pred_len.\n"
    #     "Use the above decisions to guide the shape of your forecast (turning points, slopes, recovery speed), without copying exact values.\n"
    # )
    
    # few_shot_prompt += "\nSimilar examples show the trend characterized by an abrupt, rapid decline from a peak or stabilization period, followed by a gradual, oscillating long-tail recovery toward a new equilibrium.Please follow the pattern while allowing for differences in magnitude.\n"
    few_shot_prompt += "\nBased on these examples, please solve the following similar task:\n\n"
    few_shot_prompt += base_prompt
    
    return few_shot_prompt


def ETTh_main_few_shot_reasoning(data_name, attr, look_back, pred_window, number, api_key, 
                                 temperature=0.6, top_p=0.7, num_similar_examples=10, 
                                 num_few_shot_examples=3,use_summary=False,
                                 _vision_analysis=True,
                                 _covariate_data=True):
    """
    主函数：实现相似样例检索 + 质量再排序 + few-shot提示构造的one-shot推理
    从Memory中存储的训练集结果中检索相似案例
    """

    result_dir_uq = f'results/ETTh/result_uq/{data_name}'
    
    # 加载数据
    data_dir = './datasets/' + data_name + '.csv'
    data = pd.read_csv(data_dir)

    # 取前16个月的数据
    # data = data[12 * 30 * 24 + 4 * 30 * 24 - look_back : 12 * 30 * 24 + 8 * 30 * 24]
    # date = data.loc[:, 'date'].to_numpy()
    # attr_data = data.loc[:, attr].to_numpy()
    # data = pd.DataFrame(date, columns=['date'])
    # data[attr] = attr_data
    end_idx = int(len(data) * 0.8)
    end = look_back + pred_window
    stride = 24
    max_start = end_idx - end + 1
    starts = list(range(0, max_start, stride))
    max_trainvalid_samples = len(starts)
    saved_number = max_trainvalid_samples + number

    # 取测试集的部分
    start_idx = int(len(data) * 0.8) - look_back
    if start_idx < 0:
        start_idx = 0
    data_test = data[start_idx:]
    
    # 保存原始attr用于prompt显示
    original_attr = attr


    all_attrs_dict = {
        'HUFL': 'HUFL',
        'HULL': 'HULL',
        'MUFL': 'MUFL',
        'MULL': 'MULL',
        'LUFL': 'LUFL',
        'LULL': 'LULL',
        'OT': 'OT',
        'tmax': 'tmax',
        'tmin': 'tmin'
    }#ETT   


    # 获取所有三个变量的列名映射（原始名称 -> 实际列名）
    # all_attrs_dict = {
    #     'direct_radiation': 'direct_radiation',
    #     'wind_direction_80m': 'wind_direction_80m',
    #     'wind_speed_80m': 'wind_speed_80m',
    #    'temperature_2m': 'temperature_2m',
    #    'relative_humidity_2m': 'relative_humidity_2m',
    #     'real_power': 'real_power',
    #     'precipitation': 'precipitation',
    # }#power

    # # 获取所有三个变量的列名映射（原始名称 -> 实际列名）
    # all_attrs_dict = {
    #     'mean areal precipitation': 'mean areal precipitation',
    #     'climatic potential evaporation': 'climatic potential evaporation',
    #     'daily streamflow discharge': 'daily streamflow discharge',
    # }#mopex

    # 检查并修正列名映射
    for key, value in all_attrs_dict.items():
        if value not in data.columns:
            # 尝试查找匹配的列
            matching_cols = [col for col in data.columns if value.lower().strip() in col.lower().strip() or col.lower().strip() in value.lower().strip()]
            if matching_cols:
                all_attrs_dict[key] = matching_cols[0]
    
    # 获取目标变量的实际列名
    if attr not in data.columns:
        # 尝试查找匹配的列
        matching_cols = [col for col in data.columns if attr.lower().strip() in col.lower().strip() or col.lower().strip() in attr.lower().strip()]
        if matching_cols:
            attr_col = matching_cols[0]
        else:
            # 尝试从all_attrs_dict中查找
            attr_col = all_attrs_dict.get(attr, attr)
    else:
        attr_col = attr
        
    image_path = f'./Memory/visual/image/ETTh/{data_name}/test/{data_name}_visualization_{number:03d}.png'
    if os.getenv("MEMCAST_ALLOW_MEMORY_VISUAL_FALLBACK", "0") == "1" and not os.path.exists(image_path):
        memory_image_path = f'./Memory/visual/image/ETTh/{data_name}/memory/{data_name}_visualization_{number:03d}.png'
        if os.path.exists(memory_image_path):
            image_path = memory_image_path
    meta_path = image_path.replace('.png', '.json')
    selected_covs = []


    # if os.path.exists(meta_path):
    #     try:
    #         with open(meta_path, 'r') as f:
    #             meta = json.load(f)
    #         covs = meta.get('covariates', [])
    #         if isinstance(covs, list) and len(covs) > 0:
    #             selected_covs = covs[:2]
    #     except:
    #         selected_covs = []
    # if not selected_covs:
    #     fallback = [k for k in ['mean areal precipitation', 'climatic potential evaporation', 'daily streamflow discharge'] if k in data.columns and k != original_attr]
    #     selected_covs = fallback[:2] if fallback else []
        
    # 强制添加温度协变量
    for temp_cov in ['tmax', 'tmin']:
        if temp_cov in data.columns and temp_cov not in selected_covs:
            selected_covs.append(temp_cov)
            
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
        
    # 调试信息：打印实际包含的列
    print(f"Target variable: {original_attr} (column: {attr_col})")
    print(f"Covariates: {list(covariates.keys())}")
    print(f"Data columns in output: {list(data_full.columns)}")
    
    # 滑动窗口设置：每次滑动24个时间步
    slide_window = 24
    data_lookback_test = []
    data_lookback = []
    max_samples = (len(data_full) - look_back) // slide_window + 1
    max_test_samples = (len(data_test_full) - look_back) // slide_window + 1
    for i in range(min(99, max_test_samples)):
        start_idx = i * slide_window
        end_idx = start_idx + look_back
        if end_idx <= len(data_test_full):
            data_lookback_test.append(data_test_full.iloc[start_idx:end_idx])
            
    for i in range(max_samples):
        start_idx = i * slide_window
        end_idx = start_idx + look_back
        if end_idx <= len(data_full):
            data_lookback.append(data_full.iloc[start_idx:end_idx])

    # 计算当前窗口的历史数据结束位置
    current_start_idx = number * slide_window
    current_end_idx = current_start_idx + look_back
    
    # 分别构建目标变量和协变量的数据框
    target_data = pd.DataFrame({
        'date': data_lookback_test[number]['date'],
        original_attr: data_lookback_test[number][original_attr]
    })
    
    # 准备历史样例数据 - 从Memory中加载训练集结果
    # data_lookback = []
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
        # 尝试加载视觉分析的推理结果（如果存在）
        vision_analysis = None
        vision_path_candidates = [
            f'Memory/visual/analysis/ETTh/{data_name}/test/result_{attr}_{data_name}_{look_back}_{pred_window}_{number}.json',
        ]
        if os.getenv("MEMCAST_ALLOW_MEMORY_VISUAL_FALLBACK", "0") == "1":
            vision_path_candidates.append(
                f'Memory/visual/analysis/ETTh/{data_name}/memory/result_{attr}_{data_name}_{look_back}_{pred_window}_{number}.json'
            )
        chosen_vision_path = next((path for path in vision_path_candidates if os.path.exists(path)), vision_path_candidates[0])
        if os.path.exists(chosen_vision_path):
            try:
                with open(chosen_vision_path, 'r') as f:
                    vision_results = json.load(f)
                    if vision_results and len(vision_results) > 0:
                        vision_answer_str = vision_results[0].get('answer', '')
                        if vision_answer_str:
                            # answer字段本身是一个JSON字符串，需要再次解析
                            vision_analysis = json.loads(vision_answer_str)
                            print(f"Loaded vision analysis: {list(vision_analysis.keys())}")
            except Exception as e:
                print(f"Warning: Could not load vision analysis from {chosen_vision_path}: {e}")
                vision_analysis = None
        else:
            print(f"Vision analysis file not found: {chosen_vision_path}")

    entry_map = {}
    meta_path = os.path.join("Memory", "cases", "ETTh", "vector_db", data_name, f"db_{attr}_{look_back}_{pred_window}.json")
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

            # 构建样例输入数据字符串（包含协变量）
            cols_to_include = ['date', target_col_for_example]
            for cov_key in covariates.keys():
                if cov_key in example_data.columns:
                    cols_to_include.append(cov_key)
            example_data_for_prompt = example_data[cols_to_include]
            
            # 构建样例真实值数据字符串（包含协变量）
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
            feats = extract_time_series_features(vals)
            head_vals = vals[:10]
            if debug:
                print(f"[DEBUG] hist idx={ex['index']} len={len(vals)} head={head_vals}")
                print(f"[DEBUG] features: {feats}")
    except Exception as e:
        if debug:
            print(f"[DEBUG] error printing historical samples: {e}")
    
    # 获取当前要预测的数据
    try:
        # current_data = data.iloc[number * look_back:(number + 1) * look_back]
        # current_values = current_data[attr].values
        
        current_data = target_data
        current_values = current_data[attr].values
        
        
        # 检查当前数据是否有效
        if len(current_data) == 0 or current_data[attr].isna().all():
            print(f"Error: Invalid current data for index {number}")
            return
            
        print(f"Current data shape: {current_data.shape}, values range: [{current_values.min():.3f}, {current_values.max():.3f}]")
    except Exception as e:
        print(f"Error loading current data: {e}")
        return

    _set_fixed_order_sample_number(number)
    
    # 1. 相似样例检索
    print("Step 1: Retrieving similar examples...")
    
    # Method 1: Cosine
    print("Method 1: Cosine Similarity")
    similar_examples_cosine = retrieve_similar_examples(current_values, historical_examples, 
                                                top_k=num_similar_examples)
    reranked_examples_cosine = similar_examples_cosine[:num_few_shot_examples]
    print(f"Found {len(similar_examples_cosine)} similar examples (Cosine)")
    
    # Method 2: DTW
    print("Method 2: DTW")
    similar_examples_dtw = retrieve_similar_examples_dtw(current_values, historical_examples, 
                                                top_k=num_similar_examples)
    reranked_examples_dtw = similar_examples_dtw[:num_few_shot_examples]
    print(f"Found {len(similar_examples_dtw)} similar examples (DTW)")

    # 打印部分信息
    print("Cosine Examples Indices:", [ex['index'] for ex in reranked_examples_cosine])
    print("DTW Examples Indices:", [ex['index'] for ex in reranked_examples_dtw])
        
    
    covariate_block = _build_covariate_stage_block(
        original_attr=original_attr,
        covariates=covariates,
        covariate_data=covariate_data,
        future_covariate_data=future_covariate_data,
        vision_analysis=vision_analysis,
        look_back=look_back,
        pred_window=pred_window,
    )
    base_prompt = _build_base_prompt_without_covariates(
        data_name=data_name,
        original_attr=original_attr,
        target_data=target_data,
        look_back=look_back,
        pred_window=pred_window,
        vision_analysis=vision_analysis,
    )
    print("Step 3: Running fixed-order reasoning with 4 rounds...")
    temps = [0.4,0.6,0.8]
    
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
    
    for method_name, examples in methods:
        # Construct prompt for this method
        print(f"Constructing prompt for method: {method_name}")
        few_shot_prompt = construct_few_shot_prompt(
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
            domain="ETTh",
            data_name=data_name,
            attr=attr,
            look_back=look_back,
            pred_window=pred_window,
            current_values=current_values,
            retrieved_examples=examples,
            covariate_block=covariate_block,
        )
        
        # Save prompt
        prompt_dir = f'Memory/predictions/ETTh/prompt/{data_name}'
        os.makedirs(prompt_dir, exist_ok=True)
        with open(f'{prompt_dir}/prompt_{attr}_{data_name}_{look_back}_{pred_window}_{saved_number}_{method_name}.txt', 'w') as f:
            f.write(few_shot_prompt)
            f.write("\n\n### Fixed-Order Evidence Plan\n")
            f.write(fixed_order_evidence_payload.get("block", ""))
        
        for temp in temps:
            if (str(method_name), float(temp)) in existing_pairs:
                print(f"Skip existing method={method_name}, temp={temp}")
                continue
            trajectory_count += 1
            print(f"Trajectory {trajectory_count}/{len(methods) * len(temps)}: Method={method_name}, Temp={temp}")
            
            model = deepseek_api_output(api_key=api_key, temperature=temp, top_p=top_p)
            reasoning, result, fixed_order_reasoning_rounds = _run_fixed_order_reasoning_rounds(
                model=model,
                base_prompt=few_shot_prompt,
                evidence_payload=fixed_order_evidence_payload,
                pred_window=pred_window,
            )
            
            # Parse result
            pred_values = get_result(result)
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

    # Analyze and add to dynamic memory
    print("Step 4: Analyzing memory reasoning and updating dynamic memory...")
    infer_similar_ids = []
    for ex in reranked_examples_cosine[:num_few_shot_examples]:
        idx = ex.get("index")
        if isinstance(idx, int):
            infer_similar_ids.append(f"{data_name}:{attr}:{look_back}:{pred_window}:{idx}")
    try:
        analyze_memory_reasoning(
            data_name=data_name,
            api_key=api_key,
            attr=attr,
            look_back=look_back,
            pred_window=pred_window,
            number=saved_number,
            output_dir='Memory/cases/summary/ETTh',
            overwrite=True,
            dedup_enable=True,
            train_ratio=1.0,
            debug_trace=True,
            infer_mode=True,
            infer_similar_ids=infer_similar_ids
        )
        prompt_dir = os.path.join("Memory", "cases", "origin", "ETTh", "prompt_cat")
        prompt_good = os.path.join(prompt_dir, f"prompt_good_{data_name}_{attr}_{look_back}_{pred_window}_{saved_number}.txt")
        prompt_bad = os.path.join(prompt_dir, f"prompt_bad_{data_name}_{attr}_{look_back}_{pred_window}_{saved_number}.txt")
        print(f"[TRACE] prompt_good_exists={os.path.exists(prompt_good)} path={prompt_good}")
        print(f"[TRACE] prompt_bad_exists={os.path.exists(prompt_bad)} path={prompt_bad}")
        db_path = os.path.join("Memory", "cases", "ETTh", "vector_db", data_name, f"db_{attr}_{look_back}_{pred_window}.npz")
        meta_path = os.path.splitext(db_path)[0] + ".json"
        print(f"[TRACE] vector_db_exists={os.path.exists(db_path) and os.path.exists(meta_path)} db={db_path}")
        print("Memory analysis completed.")
    except Exception as e:
        print(f"Error during memory analysis: {e}")
    
    print('Few-shot reasoning completed!')


if __name__ == "__main__":
    # 示例调用
    ETTh_main_few_shot_reasoning(
        data_name='ETTh1',
        attr='HUFL',
        look_back=96,
        pred_window=96,
        number=0,
        api_key='your-api-key-here',
        temperature=0.6,
        top_p=0.7,
        num_similar_examples=10,
        num_few_shot_examples=3,
        use_summary=True
    )
