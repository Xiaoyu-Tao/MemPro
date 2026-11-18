"""Check legacy evaluators without importing model or plotting dependencies."""

import ast
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, Mock

import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[1]
EVALUATORS = (
    REPO / "evaluate/EPF/evaluate_EPF_uqmem.py",
    REPO / "evaluate/ETTh/evaluate_ETT_uqmem.py",
)


def load_functions(path):
    """Compile real evaluator functions while stubbing unrelated heavy imports."""
    source = ast.parse(path.read_text())
    names = {"_test_result_offset", "evaluate_single_result", "evaluate_all_results"}
    module = ast.Module(
        body=[node for node in source.body if isinstance(node, ast.FunctionDef) and node.name in names],
        type_ignores=[],
    )
    namespace = {"os": os, "json": json, "np": np, "pd": Mock()}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace


class ProgressiveEvaluationTests(unittest.TestCase):
    def test_offsets_match_default_data_and_window_boundaries(self):
        cases = (
            (14496, 168, 24, 476),
            (12240, 96, 96, 401),
            (1000, 96, 96, 26),
            (239, 96, 96, 0),
            (240, 96, 96, 1),
        )
        for path in EVALUATORS:
            env = load_functions(path)
            for rows, lookback, horizon, expected in cases:
                with self.subTest(evaluator=path.parent.name, rows=rows):
                    env["pd"].read_csv.return_value = range(rows)
                    self.assertEqual(env["_test_result_offset"]("custom", lookback, horizon), expected)

    def test_single_candidate_is_evaluated_without_selector_and_preserves_state(self):
        for path in EVALUATORS:
            with self.subTest(evaluator=path.parent.name), tempfile.TemporaryDirectory() as tmp:
                env = load_functions(path)
                env["pd"].read_csv.return_value = range(400)
                ground_truth = Mock(return_value=(
                    [], [-4.0, -3.0, -2.0, -1.0], [], [-1.0, -2.0],
                    None, None, "OT", None, None,
                ))
                selector = Mock(side_effect=AssertionError("one candidate must not call the selector"))
                figure, axes = MagicMock(), MagicMock()
                pyplot = MagicMock()
                pyplot.subplots.return_value = (figure, axes)
                env.update({
                    "load_ground_truth": ground_truth,
                    "select_best_trajectory_with_llm": selector,
                    "score_trajectory": lambda *args, **kwargs: {
                        "total_score": 0.1, "jump_score": 0.1,
                        "sigma_score": 0.1, "dtw_score": 0.1, "lag_score": 0.0,
                    },
                    "MSE": lambda a, b: float(np.mean((a - b) ** 2)),
                    "MAE": lambda a, b: float(np.mean(np.abs(a - b))),
                    "plt": pyplot,
                    "visual": Mock(),
                })
                # 400 rows -> 320 pre-test rows -> 14 complete (4 -> 2) windows.
                result_dir = Path(tmp) / "result_uq/custom"
                result_dir.mkdir(parents=True)
                result_path = result_dir / "result_OT_custom_4_2_19.json"
                final_state = {"forecast": [-1.0, -2.0], "concerns": []}
                result_path.write_text(json.dumps([{
                    "index": 0, "method": "progressive", "temperature": 0.6,
                    "reasoning": "three updates", "parsed_prediction": [-1.0, -2.0],
                    "final_state": final_state,
                }]))
                with contextlib.redirect_stdout(io.StringIO()):
                    results = env["evaluate_single_result"](str(result_path), "custom", "OT", 4, 2, 19)
                selector.assert_not_called()
                ground_truth.assert_called_once_with("custom", "OT", 4, 2, 5)
                self.assertEqual(results[0]["selection_method"], "single_candidate")
                self.assertEqual(results[0]["mse"], 0.0)
                selected_path = Path(tmp) / "result_best/custom/result_OT_custom_4_2_19.json"
                selected = json.loads(selected_path.read_text())[0]
                self.assertEqual(selected["final_state"], final_state)
                self.assertEqual(selected["selection_method"], "single_candidate")


if __name__ == "__main__":
    unittest.main()
