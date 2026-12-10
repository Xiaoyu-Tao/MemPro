"""Training-only logical memory banks for progressive forecasting.

Context and wisdom share an explicit embedding backend, never a hash fallback.
The JSON/NPZ cache records the backend identity and the complete training source
fingerprint so vectors from different models cannot be silently mixed.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import threading
from typing import Any, Callable

import numpy as np
import pandas as pd


SCHEMA_VERSION = 3
_BUILD_LOCK = threading.RLock()
_READY: dict[tuple, "ProgressiveMemory"] = {}


def seasonal_naive(history, horizon: int, period: int = 24) -> list[float]:
    """Repeat the most recent season, explicitly used as the fallback forecaster."""
    values = np.asarray(history, dtype=float).reshape(-1)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Base forecast requires a nonempty finite history window")
    if horizon <= 0 or period <= 0:
        raise ValueError("Forecast horizon and seasonal period must be positive")
    return np.resize(values[-min(period, len(values)):], int(horizon)).tolist()


def extract_features(history) -> np.ndarray:
    """Same ten statistics used by the existing history-window cosine retrieval."""
    x = np.asarray(history, dtype=float).reshape(-1)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("Pattern features require nonempty finite history")
    changes = np.diff(x)
    lag = 0.0
    if x.size > 2 and np.std(x[:-1]) > 0 and np.std(x[1:]) > 0:
        lag = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    daily = [np.std(x[i:i + 24]) for i in range(0, len(x) - 23, 24)]
    return np.asarray([
        np.mean(x), np.std(x), np.min(x), np.max(x), np.median(x),
        np.polyfit(np.arange(len(x)), x, 1)[0] if len(x) > 1 else 0,
        np.mean(daily) if daily else 0, lag,
        np.mean(np.abs(changes)) if changes.size else 0,
        np.std(changes) if changes.size else 0,
    ], dtype=np.float64)


def _stats(values) -> str:
    x = np.asarray(values, dtype=float).reshape(-1)
    x = x[np.isfinite(x)]
    if not len(x):
        return "unavailable"
    slope = float(np.polyfit(np.arange(len(x)), x, 1)[0]) if len(x) > 1 else 0.0
    return f"mean={np.mean(x):.6g}, std={np.std(x):.6g}, slope={slope:.6g}, last={x[-1]:.6g}"


def summarize_context(past_df, future_df=None, *, domain, data_name, attr, covariate_columns) -> str:
    """Describe covariates only; future_df must contain only known-future columns."""
    lines = [f"Domain: {domain}; dataset/region: {data_name}; target: {attr}."]
    for col in covariate_columns:
        if col == attr or col not in past_df:
            continue
        past = pd.to_numeric(past_df[col], errors="coerce").to_numpy(dtype=float)
        lines.append(f"Context {col}; past: {_stats(past)}.")
        if future_df is not None and col in future_df:
            future = pd.to_numeric(future_df[col], errors="coerce").to_numpy(dtype=float)
            valid_past, valid_future = past[np.isfinite(past)], future[np.isfinite(future)]
            delta = float(np.mean(valid_future) - np.mean(valid_past)) if len(valid_future) and len(valid_past) else None
            lines.append(f"Context {col}; known future: {_stats(future)}; mean change={delta}.")
    if future_df is not None and "date" in future_df:
        dates = pd.to_datetime(future_df["date"], errors="coerce")
        if dates.notna().all() and len(dates):
            hours = ", ".join(str(hour) for hour in dates.dt.hour)
            lines.append(f"Forecast hour of day by step: {hours}.")
    if len(lines) == 1:
        lines.append("No numeric covariates available.")
    return "\n".join(lines)


def _read_json(path: Path, default=None):
    if not path.exists():
        return default
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _unit_rows(vectors, rows: int | None = None) -> np.ndarray:
    x = np.asarray(vectors, dtype=np.float64)
    if x.ndim != 2 or (rows is not None and len(x) != rows) or (len(x) and not x.shape[1]) or not np.isfinite(x).all():
        raise ValueError("Embedding backend returned invalid vectors or an unexpected row count")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if len(x) and np.any(norms == 0):
        raise ValueError("Embedding backend returned a zero vector")
    return x / np.where(norms == 0, 1.0, norms)


def _embedding_backend(api_key: str):
    model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    url = os.getenv("EMBEDDING_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    identity = f"openai:{url.rstrip('/')}:{model}"

    def embed(texts):
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key, base_url=url)
            vectors = []
            for start in range(0, len(texts), 64):
                response = client.embeddings.create(model=model, input=texts[start:start + 64])
                vectors.extend(item.embedding for item in sorted(response.data, key=lambda item: item.index))
            return vectors
        except Exception as error:
            raise RuntimeError(
                f"Progressive Context/Wisdom embedding failed with {model}. "
                "Configure OPENAI_EMBEDDING_MODEL and EMBEDDING_BASE_URL for an embeddings-capable provider. "
                "No hash fallback is used."
            ) from error

    return embed, identity


def _resolve_summary(root: Path, name: str) -> Path:
    path = Path(name)
    return path if path.is_absolute() else root / path


def _confidence(value) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, result) if np.isfinite(result) else 0.0


def _validate_law(rule):
    kind = rule.get("kind")
    if kind not in {"length", "finite", "range", "max_abs_change", "boundary"}:
        raise ValueError("Unsupported law rule; use length, finite, range, max_abs_change, or boundary")
    fields = ("min", "max") if kind == "range" else (("value",) if kind in {"length", "max_abs_change", "boundary"} else ())
    if kind == "range" and not any(rule.get(key) is not None for key in fields):
        raise ValueError("Range law requires a min or max bound")
    for key in fields:
        value = rule.get(key)
        if kind == "range" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"Law {kind} requires a finite numeric {key}")
    if kind == "range" and rule.get("min") is not None and rule.get("max") is not None and rule["min"] > rule["max"]:
        raise ValueError("Range law min cannot exceed max")
    if kind in {"length", "max_abs_change", "boundary"} and rule["value"] < 0:
        raise ValueError(f"Law {kind} value cannot be negative")
    if kind == "length" and (rule["value"] <= 0 or int(rule["value"]) != rule["value"]):
        raise ValueError("Length law value must be a positive integer")


def _case_index(case, fallback: int) -> int:
    value = case.get("file_index", case.get("index", fallback))
    try:
        return int(value)
    except (ValueError, TypeError):
        return -1


def _wisdom_items(summary, source_index: int, valid_indices: set[int], attr, look_back, pred_window):
    for group, sign in (("good_cases_distilled", "success"), ("bad_cases_distilled", "failure")):
        for case in summary.get(group) or []:
            if not isinstance(case, dict) or _case_index(case, source_index) not in valid_indices:
                continue
            if any(case.get(key) not in (None, wanted) for key, wanted in
                   (("file_attr", attr), ("file_look_back", look_back), ("file_pred_window", pred_window))):
                continue
            items = case.get("distilled") or []
            if isinstance(items, dict):
                items = [items]
            for item in items:
                if isinstance(item, dict):
                    yield sign, item
    for item in summary.get("refined_distilled") or []:
        if isinstance(item, dict):
            sign = "failure" if item.get("failure_analysis") or item.get("preventative_rule") else "success"
            yield sign, item


def _item_text(item) -> str:
    fields = ("when_to_use", "experience", "success_insight", "failure_analysis", "preventative_rule", "meta_logic", "tags")
    return "\n".join(f"{key}: {json.dumps(item[key], ensure_ascii=False)}" for key in fields if item.get(key))


class ProgressiveMemory:
    def __init__(self, banks, arrays, embedder, identity):
        self.banks = banks
        self.arrays = arrays
        self.embedder = embedder
        self.embedding_identity = identity

    @staticmethod
    def _take(entries, scores, k):
        if k <= 0 or not entries:
            return []
        order = np.argsort(-np.asarray(scores), kind="stable")[:k]
        return [dict(entries[int(i)], similarity=float(scores[int(i)])) for i in order]

    def _pattern_scores(self, sample, bank):
        if not self.banks[bank]:
            return np.zeros(0)
        query = (extract_features(sample["history"]) - self.arrays["feature_mean"]) / self.arrays["feature_scale"]
        vectors = (self.arrays[f"{bank}_features"] - self.arrays["feature_mean"]) / self.arrays["feature_scale"]
        denom = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query)
        return np.divide(vectors @ query, denom, out=np.zeros(len(vectors)), where=denom > 0)

    def search_pattern(self, sample, k=3):
        return self._take(self.banks["pattern"], self._pattern_scores(sample, "pattern"), k)

    def search_prior(self, sample, k=3):
        return self._take(self.banks["prior"], self._pattern_scores(sample, "prior"), k)

    def _search_text(self, bank, query, k):
        if not self.banks[bank] or k <= 0:
            return []
        query_vector = _unit_rows(self.embedder([query]), 1)[0]
        vectors = self.arrays[f"{bank}_vectors"]
        if vectors.shape[1] != len(query_vector):
            raise ValueError("Query embedding dimension differs from cached memory; rebuild with the same embedding model")
        return self._take(self.banks[bank], vectors @ query_vector, k)

    def search_context(self, query, k=3):
        return self._search_text("context", query, k)

    def search_wisdom(self, query, k=3):
        return self._search_text("wisdom", query, k)

    def select_laws(self, sample, state):
        # Explicit applicability only: no global non-negativity for electricity prices.
        return [dict(rule, similarity=1.0, confidence=rule.get("confidence", 1.0))
                for rule in self.banks["law"]
                if all(rule.get(key) in (None, "*", sample.get(key))
                       for key in ("domain", "data_name", "attr", "pred_window"))]


    def retrieve(self, bank, sample, questions, k):
        """Rank eligible entries by source-specific base score plus question relevance."""
        entries = self.banks[bank]
        indices = [
            index for index, entry in enumerate(entries)
            if bank != "law" or (
                entry["kind"] not in {"length", "finite"}
                and all(entry.get(key) in (None, "*", sample.get(key))
                        for key in ("domain", "data_name", "attr", "pred_window"))
            )
        ]
        if k <= 0 or not indices:
            return []

        vectors = self.arrays[f"{bank}_vectors"][indices]
        base_query = None
        if bank in {"context", "wisdom"}:
            base_query = (
                f"{sample.get('context_summary', '')}\n"
                f"Observed target history statistics: {_stats(sample['history'])}."
            )
        queries = ([base_query] if base_query is not None else []) + list(questions)
        query_vectors = _unit_rows(self.embedder(queries), len(queries)) if queries else None
        if bank in {"prior", "pattern"}:
            similarity = self._pattern_scores(sample, bank)[indices]
        elif base_query is not None:
            similarity = vectors @ query_vectors[0]
        else:
            similarity = np.ones(len(indices))
        confidence = np.asarray([_confidence(entries[i].get("confidence", 0)) for i in indices])
        base_score = similarity + confidence
        bonus = np.zeros(len(indices))
        if questions:
            question_vectors = query_vectors[-len(questions):]
            bonus = np.maximum(0.0, np.max(vectors @ question_vectors.T, axis=1))

        ranking = np.argsort(-(base_score + bonus), kind="stable")[:k]
        return [
            dict(entries[indices[i]], similarity=float(similarity[i]),
                 base_score=float(base_score[i]), question_bonus=float(bonus[i]),
                 retrieval_score=float(base_score[i] + bonus[i]))
            for i in ranking
        ]


def prepare_memory(*, domain, data_name, attr, look_back, pred_window, training_data,
                   covariate_columns, api_key, repo_root=".", stride=24,
                   known_future_covariates=None, embedder: Callable | None = None,
                   embedding_identity: str | None = None, require_model_priors=False,
                   artifact_root=None, embed_text=True):
    """Build/cache all banks from the supplied training partition, never test rows.

    Custom embedders accept list[str] and return a 2-D numeric array; an explicit
    identity is required to make offline tests and alternative backends cache-safe.
    Exported train_history/train_pred arrays use the same stride-window indices.
    """
    if min(look_back, pred_window, stride) <= 0:
        raise ValueError("Window lengths and stride must be positive")
    if attr not in training_data:
        raise ValueError(f"Target column {attr!r} is absent from training data")
    root = Path(repo_root).resolve()
    artifacts = Path(artifact_root).resolve() if artifact_root is not None else root
    covariates = [c for c in covariate_columns if c != attr and c in training_data]
    future_columns = ([c for c in covariates if "forecast" in c.lower()]
                      if known_future_covariates is None else [c for c in known_future_covariates if c in covariates])
    if not embed_text:
        embedding_identity = "disabled"
    elif embedder is None:
        embedder, embedding_identity = _embedding_backend(api_key)
    elif not embedding_identity:
        raise ValueError("Custom embedder requires embedding_identity for cache safety")

    metadata_path = artifacts / "Memory" / "cases" / domain / "vector_db" / data_name / f"db_{attr}_{look_back}_{pred_window}.json"
    metadata = _read_json(metadata_path, {})
    source_entries = metadata.get("entries", []) if isinstance(metadata, dict) else []
    starts = list(range(0, len(training_data) - look_back - pred_window + 1, stride))
    if not starts:
        raise ValueError("Training partition has no complete lookback + forecast window")
    valid_indices = set(range(len(starts)))
    summaries = {}
    sources = []
    for entry in source_entries:
        if not isinstance(entry, dict):
            continue
        parts = str(entry.get("id", "")).split(":")
        if len(parts) != 5 or parts[:4] != [data_name, attr, str(look_back), str(pred_window)]:
            continue
        try:
            index = int(parts[4])
        except ValueError:
            continue
        if index not in valid_indices or not entry.get("summary_file"):
            continue
        path = _resolve_summary(artifacts, entry["summary_file"])
        payload = _read_json(path)
        if isinstance(payload, dict):
            summaries[index] = (entry, payload)
            sources.append((str(path), path.read_bytes()))

    law_path = artifacts / "Memory" / "laws" / domain / f"{data_name}.json"
    law_payload = _read_json(law_path, [])
    laws = law_payload.get("laws", []) if isinstance(law_payload, dict) else law_payload
    if not isinstance(laws, list):
        raise ValueError("Law memory must be a list or an object with a laws list")
    rules = [
        {"id": "length", "kind": "length", "value": pred_window, "text": f"Return exactly {pred_window} forecast values."},
        {"id": "finite", "kind": "finite", "text": "All forecast values must be finite."},
    ]
    for position, rule in enumerate(laws):
        if not isinstance(rule, dict):
            raise ValueError("Each law memory entry must be an object")
        _validate_law(rule)
        applies_here = all(rule.get(key) in (None, "*", wanted) for key, wanted in
                           (("domain", domain), ("data_name", data_name), ("attr", attr), ("pred_window", pred_window)))
        if applies_here and rule["kind"] == "length" and rule["value"] != pred_window:
            raise ValueError("Applicable length law must match the requested forecast horizon")
        rules.append(dict(rule, id=rule.get("id", f"custom-law-{position}"), confidence=_confidence(rule.get("confidence", 1.0))))

    model_dir = artifacts / "SmallModelPred" / data_name
    prior_paths = [model_dir / "train_history.npy", model_dir / "train_pred.npy"]
    if prior_paths[0].exists() != prior_paths[1].exists():
        raise ValueError("Historical model priors require both train_history.npy and train_pred.npy")
    patterns_path = artifacts / "Memory" / "pattern" / domain / data_name
    if require_model_priors and not prior_paths[0].exists():
        raise FileNotFoundError(f"TimeXer training exports are required in {model_dir}")
    pattern_payloads = {}
    for index in valid_indices:
        path = patterns_path / f"pattern_{attr}_{data_name}_{look_back}_{pred_window}_{index}.json"
        payload = _read_json(path)
        if isinstance(payload, dict):
            pattern_payloads[index] = payload
            sources.append((str(path), path.read_bytes()))

    fingerprint = hashlib.sha256()
    options = dict(schema=SCHEMA_VERSION, domain=domain, data_name=data_name, attr=attr,
                   look_back=look_back, pred_window=pred_window, stride=stride,
                   covariates=covariates, future_columns=future_columns, embedding_identity=embedding_identity,
                   training_rows=len(training_data), training_window_count=len(starts),
                   require_model_priors=require_model_priors, embed_text=embed_text)
    fingerprint.update(json.dumps(options, sort_keys=True).encode())
    date_columns = ["date"] if "date" in training_data else []
    selected = training_data[[attr] + covariates + date_columns]
    fingerprint.update(pd.util.hash_pandas_object(selected, index=False).values.tobytes())
    fingerprint.update(json.dumps(source_entries, sort_keys=True).encode())
    fingerprint.update(json.dumps(rules, sort_keys=True).encode())
    for name, content in sorted(sources):
        fingerprint.update(name.encode())
        fingerprint.update(content)
    for path in prior_paths:
        if path.exists():
            fingerprint.update(path.read_bytes())
    stamp = fingerprint.hexdigest()
    cache_base = root / "Memory" / "progressive" / domain / data_name / f"db_{attr}_{look_back}_{pred_window}"
    key = (str(cache_base), stamp)
    with _BUILD_LOCK:
        if key in _READY:
            return _READY[key]
        json_path, npz_path = Path(str(cache_base) + ".json"), Path(str(cache_base) + ".npz")
        try:
            cached = _read_json(json_path, {})
        except (OSError, ValueError):
            cached = {}
        if cached.get("fingerprint") == stamp and cached.get("embedding_identity") == embedding_identity and npz_path.exists():
            try:
                with np.load(npz_path, allow_pickle=False) as values:
                    arrays = {name: values[name].copy() for name in values.files}
                if str(arrays.pop("cache_fingerprint")) != stamp:
                    raise ValueError("Cache metadata and vector files have different fingerprints")
                banks = cached["banks"]
                for bank in banks if embed_text else ():
                    arrays[f"{bank}_vectors"] = _unit_rows(arrays[f"{bank}_vectors"], len(banks[bank]))
                memory = ProgressiveMemory(banks, arrays, embedder, embedding_identity)
                _READY[key] = memory
                return memory
            except (KeyError, ValueError, OSError):
                pass  # A truncated/incomplete cache is rebuilt under the build lock.

        prior_histories = prior_predictions = None
        if prior_paths[0].exists():
            prior_histories = np.load(prior_paths[0], allow_pickle=False)
            prior_predictions = np.load(prior_paths[1], allow_pickle=False)
            length = len(prior_histories)
            if length != len(prior_predictions) or length > len(starts) or (require_model_priors and length != len(starts)):
                raise ValueError("Training model prior arrays do not match training stride-window indices")

        banks = {name: [] for name in ("pattern", "prior", "context", "wisdom", "law")}
        banks["law"] = rules
        feature_rows, history_rows = [], []
        for index, start in enumerate(starts):
            past = training_data.iloc[start:start + look_back]
            future = training_data.iloc[start + look_back:start + look_back + pred_window]
            history = pd.to_numeric(past[attr], errors="coerce").to_numpy(dtype=float)
            target = pd.to_numeric(future[attr], errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(history).all() or not np.isfinite(target).all():
                continue
            case_id = f"{data_name}:{attr}:{look_back}:{pred_window}:{index}"
            confidence = _confidence(summaries.get(index, ({}, {}))[0].get("confidence", 0))
            shared = dict(index=index, confidence=confidence, confidence_kind="feedback_counter",
                          domain=domain, data_name=data_name,
                          attr=attr, pred_window=pred_window, training_end=start + look_back + pred_window)
            pattern = pattern_payloads.get(index, {}).get("data_pattern")
            text = pattern if isinstance(pattern, str) and pattern.strip() else f"Observed training continuation: {_stats(target)}."
            banks["pattern"].append(dict(shared, id=f"pattern:{case_id}", text=text, type="pattern"))
            feature_rows.append(extract_features(history))
            history_rows.append(history)
            forecast, forecaster = seasonal_naive(history, pred_window), "seasonal_naive"
            if prior_histories is not None and index < len(prior_histories):
                model_history = np.asarray(prior_histories[index], dtype=float).reshape(-1)
                model_forecast = np.asarray(prior_predictions[index], dtype=float).reshape(-1)
                if model_history.shape != history.shape or not np.allclose(model_history, history, rtol=1e-5, atol=1e-5):
                    raise ValueError(f"Training prior history alignment failed at sample {index}")
                if len(model_forecast) != pred_window or not np.isfinite(model_forecast).all():
                    raise ValueError(f"Training prior prediction has invalid horizon/values at sample {index}")
                forecast, forecaster = model_forecast.tolist(), "exported_base_model"
            mae = float(np.mean(np.abs(np.asarray(forecast) - target)))
            reliability = float(1 / (1 + mae / max(float(np.mean(np.abs(target))), 1e-8)))
            banks["prior"].append(dict(shared, id=f"prior:{case_id}", type="prior", forecast=forecast,
                                       forecaster=forecaster, confidence=reliability,
                                       confidence_kind="relative_training_mae",
                                       text=f"{forecaster} training prediction; MAE={mae:.6g}; reliability={reliability:.6g}."))
            if covariates or "date" in past:
                text = summarize_context(past, future[future_columns + date_columns], domain=domain, data_name=data_name,
                                         attr=attr, covariate_columns=covariates)
                banks["context"].append(dict(shared, id=f"context:{case_id}", text=text, type="context"))
            if index in summaries:
                _, summary = summaries[index]
                for n, (sign, item) in enumerate(_wisdom_items(summary, index, valid_indices, attr, look_back, pred_window)):
                    text = _item_text(item)
                    if text:
                        banks["wisdom"].append(dict(shared, id=f"wisdom:{case_id}:{n}", type=sign,
                                                   text=f"{sign.upper()} experience:\n{text}"))

        if not feature_rows:
            raise ValueError("Training partition contains no finite complete forecasting cases")
        features = np.asarray(feature_rows)
        feature_scale = np.std(features, axis=0)
        arrays = dict(pattern_features=features, prior_features=features.copy(),
                      feature_mean=np.mean(features, axis=0), feature_scale=np.where(feature_scale > 0, feature_scale, 1.0))
        arrays["training_histories"] = np.asarray(history_rows)
        arrays["training_indices"] = np.asarray([entry["index"] for entry in banks["pattern"]])
        if embed_text:
            texts = [entry.get("text") or json.dumps(entry, sort_keys=True)
                     for entries in banks.values() for entry in entries]
            embedded = _unit_rows(embedder(texts), len(texts))
            offset = 0
            for bank, entries in banks.items():
                arrays[f"{bank}_vectors"] = embedded[offset:offset + len(entries)]
                offset += len(entries)
        cache_base.parent.mkdir(parents=True, exist_ok=True)
        # Write via temporary paths so concurrent readers never see a partially written pair.
        temp_npz = npz_path.with_name(npz_path.name + f".{os.getpid()}.tmp")
        temp_json = json_path.with_name(json_path.name + f".{os.getpid()}.tmp")
        with temp_npz.open("wb") as stream:
            np.savez_compressed(stream, cache_fingerprint=np.asarray(stamp), **arrays)
        manifest = dict(options, fingerprint=stamp, banks=banks,
                        sources={"legacy_index": str(metadata_path), "laws": str(law_path),
                                 "summaries": sorted({name for name, _ in sources}),
                                 "prior_exports": [str(path) for path in prior_paths if path.exists()]})
        temp_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(temp_npz, npz_path)
        os.replace(temp_json, json_path)
        memory = ProgressiveMemory(banks, arrays, embedder, embedding_identity)
        _READY[key] = memory
        return memory
