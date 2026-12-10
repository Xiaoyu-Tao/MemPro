"""Build memory and run the manuscript's forecasting experiments."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import statistics

import numpy as np
import pandas as pd

from utils.experiment_protocol import EXPERIMENTS, paper_split
from utils.memcast_reasoning import ConfidenceFeedback, run_memcast
from utils.paper_memory import build_paper_memory, require_training_memory, write_json
from utils.progressive_memory import prepare_memory
from utils.progressive_pipeline import _known_future_columns, forecast_inputs, run_progressive_sample
from utils.progressive_reasoning import RETRIEVAL_ORDERS, SOURCE_NAMES


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    k: int = 3
    temperature: float = 0.6
    top_p: float = 0.7
    trajectories: int = 4
    similarity_weight: float = 0.5
    dtw_gamma: float = 1.0
    ma_window: int = 24

    def validate(self, look_back):
        counts = (self.k, self.trajectories, self.ma_window)
        if (any(type(count) is not int or count < 1 for count in counts)
                or self.ma_window > look_back):
            raise ValueError("Invalid retrieval budget, trajectory count or MA window")
        if not 0 <= self.temperature <= 2 or not 0 < self.top_p <= 1:
            raise ValueError("Invalid temperature or top_p")
        if not 0 <= self.similarity_weight <= 1 or not np.isfinite(self.dtw_gamma) or self.dtw_gamma <= 0:
            raise ValueError("Invalid composite-similarity configuration")
        return self


def run_phase(
    *, args, data, split, phase, dataset_spec, settings, memory, model, output,
):
    domain, attr, look_back, horizon = dataset_spec
    origins = split.origins(phase, horizon)
    if args.samples is not None:
        origins = origins[:args.samples]
    if not origins:
        raise ValueError(f"No complete {phase} forecast windows")
    targets = data[attr].to_numpy(dtype=float)
    feedback = ConfidenceFeedback()
    errors = []
    for number, origin in enumerate(origins):
        target = targets[origin:origin + horizon]
        if not np.isfinite(target).all():
            raise ValueError(f"Non-finite ground truth for {phase} window at origin {origin}")
        if args.method == "mempro":
            result = run_progressive_sample(
                args.dataset, attr, look_back, horizon, number, "", domain=domain,
                model=model, data=data, memory=memory, split=split, phase=phase,
                artifact_root=args.artifacts, output_dir=output / "trajectories",
                require_timexer=not args.allow_seasonal_naive,
                top_k=settings.k, temperature=settings.temperature, top_p=settings.top_p,
                fixed_retrieval=args.fixed_retrieval, disabled_sources=args.without,
                retrieval_order=args.retrieval_order,
            )
        else:
            sample, prompt, _, _ = forecast_inputs(
                data, origin - look_back, origin, horizon,
                domain=domain, data_name=args.dataset, attr=attr, input_context=args.input_context,
            )
            feedback.observe_until(origin, targets)
            result = run_memcast(
                model=model, prompt=prompt, sample=sample, memory=memory, feedback=feedback.scores,
                top_k=settings.k, trajectories=settings.trajectories,
                similarity_weight=settings.similarity_weight, dtw_gamma=settings.dtw_gamma,
                disabled_sources=args.without, aggregation=args.aggregation,
            )
            if not args.no_confidence_adaptation:
                feedback.add(origin, result["parsed_prediction"], sample["history"],
                             result["used_entry_ids"], settings.ma_window)
            result.update(origin=origin, phase=phase)
            write_json(output / "trajectories" / f"origin_{origin}.json", result)

        residual = np.asarray(result["parsed_prediction"]) - target
        errors.append({"origin": origin, "mse": float(np.mean(residual ** 2)),
                       "mae": float(np.mean(np.abs(residual))),
                       "verified": bool(result["verification"]["passed"]),
                       "update_errors": len(result.get("update_errors", []))})
    report = {
        "mse": statistics.mean(item["mse"] for item in errors),
        "mae": statistics.mean(item["mae"] for item in errors),
        "windows": len(errors),
        "verified_windows": sum(item["verified"] for item in errors),
        "windows_with_update_errors": sum(item["update_errors"] > 0 for item in errors),
        "errors": errors,
    }
    write_json(output / "metrics.json", report)
    return report


def read_dataset(path, attr, *, deduplicate=False):
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip()
    if attr not in frame or "date" not in frame:
        raise ValueError(f"{path.name} requires date and {attr} columns")
    original_rows = len(frame)
    dates = pd.to_datetime(frame["date"], errors="raise")
    if dates.isna().any():
        raise ValueError(f"{path.name} contains missing dates")
    if deduplicate:
        frame = frame.loc[~frame.duplicated()].copy()
        dates = dates.loc[frame.index]
        frame = frame.loc[dates.sort_values(kind="stable").index].reset_index(drop=True)
        dates = dates.sort_values(kind="stable")
    if dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError(
            f"{path.name} requires unique ascending timestamps. For identical duplicate "
            "records, rerun with --deduplicate-identical-rows after confirming the data version."
        )
    return frame, original_rows - len(frame)


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build-memory", "run"))
    parser.add_argument("dataset", choices=sorted(EXPERIMENTS))
    parser.add_argument("--method", choices=("memcast", "mempro"), default="mempro")
    parser.add_argument("--artifacts", type=Path, required=True, help="Partition-specific memory and TimeXer exports")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "datasets")
    parser.add_argument("--deduplicate-identical-rows", action="store_true",
                        help="Drop exact duplicate records and sort by date before splitting")
    parser.add_argument("--output", type=Path, help="New output directory for a run")
    parser.add_argument("--validation-split", action="store_true", help="Use 6:2:2 or 7:1:2 when tuning")
    parser.add_argument("--grid", type=Path, help="JSON list of Settings overrides to select on validation")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--samples", type=int, help="Limit the number of origins per validation/test run")
    parser.add_argument("--llm-model", default="gpt-5")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.7)
    parser.add_argument("--trajectories", type=int, default=4)
    parser.add_argument("--ma-window", type=int, default=24)
    parser.add_argument("--similarity-weight", type=float, default=0.5)
    parser.add_argument("--dtw-gamma", type=float, default=1.0)
    parser.add_argument("--wisdom-quantile", type=float, default=0.4)
    parser.add_argument("--fixed-retrieval", action="store_true")
    parser.add_argument("--without", nargs="+", choices=sorted(SOURCE_NAMES), default=[])
    parser.add_argument("--retrieval-order", choices=RETRIEVAL_ORDERS, default="progressive")
    parser.add_argument("--aggregation", choices=("wisdom", "mean", "single"), default="wisdom")
    parser.add_argument("--input-context", choices=("full", "static", "dynamic", "none"), default="full")
    parser.add_argument("--no-confidence-adaptation", action="store_true")
    parser.add_argument("--allow-seasonal-naive", action="store_true", help="Permit fallback for diagnostic runs")
    args = parser.parse_args()
    if args.action == "run" and args.output is None:
        parser.error("run requires a new --output directory")
    if args.action == "build-memory" and args.grid is not None:
        parser.error("build-memory uses --validation-split; supply --grid to run")
    if args.runs < 1 or (args.samples is not None and args.samples < 1):
        parser.error("--runs and --samples must be positive")
    if args.method == "memcast" and set(args.without) - {"pattern", "wisdom", "law"}:
        parser.error("MemCast's retrieval sources are pattern, wisdom, and law")
    return args


def main():
    from dotenv import load_dotenv
    from utils.api_ouput import deepseek_api_output

    load_dotenv(ROOT / ".env")
    args = _arguments()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or not os.getenv("OPENAI_BASE_URL"):
        raise ValueError("Configure OPENAI_API_KEY and OPENAI_BASE_URL for the inference gateway")

    spec = EXPERIMENTS[args.dataset]
    domain, attr, look_back, horizon = spec
    data, dropped = read_dataset(
        args.dataset_dir / f"{args.dataset}.csv", attr,
        deduplicate=args.deduplicate_identical_rows,
    )
    split = paper_split(len(data), domain, tuning=args.validation_split or args.grid is not None)
    training = data.iloc[:split.train_end]
    settings = Settings(
        k=args.k, temperature=args.temperature, top_p=args.top_p,
        trajectories=args.trajectories, similarity_weight=args.similarity_weight,
        dtw_gamma=args.dtw_gamma, ma_window=args.ma_window,
    ).validate(look_back)

    def make_model(config):
        return deepseek_api_output(api_key=api_key, model_id=args.llm_model,
                                   temperature=config.temperature, top_p=config.top_p)

    if args.action == "build-memory":
        report = build_paper_memory(
            training=training, model=make_model(settings), root=args.artifacts,
            domain=domain, dataset=args.dataset, attr=attr, look_back=look_back, horizon=horizon,
            quantile=args.wisdom_quantile, similarity_weight=settings.similarity_weight,
            dtw_gamma=settings.dtw_gamma,
        )
        print(json.dumps(dict(report, dropped_identical_rows=dropped), indent=2))
        return

    require_training_memory(args.artifacts, domain, args.dataset, training)
    covariates = [column for column in training.select_dtypes(include="number").columns if column != attr]
    future_covariates = _known_future_columns(covariates)
    memory = prepare_memory(
        domain=domain, data_name=args.dataset, attr=attr, look_back=look_back,
        pred_window=horizon, training_data=training, covariate_columns=covariates,
        known_future_covariates=future_covariates, api_key=api_key, repo_root=str(args.artifacts),
        require_model_priors=args.method == "mempro" and not args.allow_seasonal_naive,
        embed_text=args.method == "mempro",
    )
    for source in ("pattern", "wisdom", "law"):
        entries = memory.banks[source]
        if source == "law":
            entries = [rule for rule in entries if rule["kind"] not in {"length", "finite"}]
        if source not in args.without and not entries:
            raise ValueError(f"Enabled source {source} has no training-derived entries")

    if args.grid is not None:
        grid = json.loads(args.grid.read_text(encoding="utf-8"))
        if not isinstance(grid, list) or not grid or not all(isinstance(item, dict) for item in grid):
            raise ValueError("The tuning grid must contain one or more configuration objects")
        options = [replace(settings, **item).validate(look_back) for item in grid]
    args.output.mkdir(parents=True)
    validation = []
    if args.grid is not None:
        for index, option in enumerate(options):
            report = run_phase(
                args=args, data=data, split=split, phase="validation", dataset_spec=spec, settings=option,
                memory=memory, model=make_model(option), output=args.output / "validation" / f"option_{index + 1}",
            )
            validation.append({"settings": asdict(option), "mse": report["mse"], "mae": report["mae"]})
        winner = min(range(len(options)), key=lambda index: validation[index]["mse"])
        settings = options[winner]
        write_json(args.output / "validation_selection.json",
                   {"criterion": "validation_mse", "options": validation, "selected": winner + 1})

    reports = []
    for run in range(args.runs):
        report = run_phase(
            args=args, data=data, split=split, phase="test", dataset_spec=spec, settings=settings,
            memory=memory, model=make_model(settings), output=args.output / f"run_{run + 1}",
        )
        reports.append({key: report[key] for key in ("mse", "mae", "windows", "verified_windows",
                                                    "windows_with_update_errors")})
    summary = {
        "method": args.method, "dataset": args.dataset, "model": args.llm_model,
        "split": asdict(split), "settings": asdict(settings), "runs": reports,
        "dropped_identical_rows": dropped,
        "fixed_retrieval": args.fixed_retrieval, "disabled_sources": args.without,
        "retrieval_order": args.retrieval_order, "aggregation": args.aggregation,
        "input_context": args.input_context, "confidence_adaptation": not args.no_confidence_adaptation,
    }
    for metric in ("mse", "mae"):
        scores = [report[metric] for report in reports]
        summary[metric] = {"mean": statistics.mean(scores),
                           "sample_std": statistics.stdev(scores) if len(scores) > 1 else None}
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
