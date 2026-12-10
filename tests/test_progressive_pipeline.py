"""Offline tests for real CSV slicing, model alignment, and saved result compatibility."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from utils.progressive_pipeline import _load_base_forecast, run_progressive_sample
from utils.progressive_memory import prepare_memory


class Memory:
    def search_pattern(self, sample, k):
        return [{"id": "pattern:train", "text": "Stable training pattern", "similarity": 0.8}]

    def search_prior(self, sample, k):
        return [{"id": "prior:train", "text": "Training anchor", "forecast": [1.] * sample["pred_window"], "confidence": 0.7}]

    def search_context(self, query, k):
        return [{"id": "context:another_train", "text": "Load stayed stable", "similarity": 0.9}]

    def search_wisdom(self, query, k):
        return [{"id": "wisdom:third_train", "text": "Avoid overreacting", "type": "negative", "similarity": 0.9}]

    def select_laws(self, sample, state):
        return []


class Model:
    def __init__(self, horizon):
        self.horizon = horizon
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return None, json.dumps({
            "forecast": [-1.] * self.horizon,
            "adjustment": "Keep a negative price supported by the anchor.",
            "context_summary": "Historical load is stable.",
            "concerns": ["Check wind sensitivity"],
        })


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "datasets").mkdir()
        self.data = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=200, freq="h").astype(str),
            "OT": np.arange(200, dtype=float),
            "load": np.arange(200, dtype=float) + 100,
            "Wind forecast": np.arange(200, dtype=float) + 300,
        })
        self.data.to_csv(self.root / "datasets" / "NP.csv", index=False)

    def tearDown(self):
        self.temp.cleanup()

    def run_sample(self, **kwargs):
        return run_progressive_sample(
            "NP", "OT", 24, 4, 0, "unused", domain="EPF",
            repo_root=self.root, **kwargs,
        )

    def test_single_trajectory_and_strict_training_boundary(self):
        model = Model(4)
        captured = {}

        def prepare(**kwargs):
            captured.update(kwargs)
            return Memory()

        with patch.dict(os.environ, {}, clear=True):
            with patch("utils.progressive_pipeline.prepare_memory", side_effect=prepare):
                result = self.run_sample(model=model)

        self.assertEqual(len(model.prompts), 3)
        self.assertEqual(len(captured["training_data"]), 160)
        self.assertEqual(captured["known_future_covariates"], ["Wind forecast"])
        self.assertEqual(result["base_forecaster"], "seasonal_naive_24")
        self.assertEqual(result["parsed_prediction"], [-1.] * 4)
        self.assertEqual(result["sample_number"], 0)
        self.assertEqual(result["saved_number"], 6)
        output = self.root / "results/EPF/result_uq/NP/result_OT_NP_24_4_6.json"
        saved = json.loads(output.read_text())
        self.assertEqual(len(saved), 1)
        self.assertTrue({"index", "method", "reasoning", "answer", "parsed_prediction", "final_state"} <= saved[0].keys())
        self.assertIn("load", captured["covariate_columns"])

    def test_future_observations_not_in_context(self):
        # A test-target sentinel must not enter the prompt or context summary.
        self.data.loc[160:163, "OT"] = 9999999
        self.data.loc[160:163, "load"] = 8888888
        self.data.to_csv(self.root / "datasets/NP.csv", index=False)
        model = Model(4)
        with patch.dict(os.environ, {}, clear=True):
            result = self.run_sample(model=model, memory=Memory())
        combined = "\n".join(model.prompts) + json.dumps(result["initial_state"])
        self.assertNotIn("9999999", combined)
        self.assertNotIn("8888888", combined)

    def test_full_training_memory_to_saved_trajectory(self):
        summary_dir = self.root / "Memory/cases/EPF/vector_db/NP"
        summary_dir.mkdir(parents=True)
        summary_file = summary_dir / "training_summary.json"
        summary_file.write_text(json.dumps({"bad_cases_distilled": [{
            "file_index": 0,
            "distilled": [{
                "when_to_use": "Wind forecast increases",
                "failure_analysis": "Applying a short-lived effect to every horizon",
                "preventative_rule": "Adjust only the affected periods",
            }],
        }]}))
        (summary_dir / "db_OT_24_4.json").write_text(json.dumps({"entries": [{
            "id": "NP:OT:24:4:0", "summary_file": str(summary_file), "confidence": 0.5,
        }]}))
        calls = []

        def embed(texts):
            calls.append(list(texts))
            return np.array([[1., 1. if "wind" in text.lower() else 0.5] for text in texts])

        def prepare(**kwargs):
            return prepare_memory(**kwargs, embedder=embed, embedding_identity="offline:test-pipeline")

        with patch.dict(os.environ, {}, clear=True):
            with patch("utils.progressive_pipeline.prepare_memory", side_effect=prepare):
                result = self.run_sample(model=Model(4))
        self.assertTrue(result["verification"]["passed"])
        rounds = result["fixed_order_reasoning_rounds"]
        self.assertTrue(rounds[0]["retrieved_evidence"])
        self.assertTrue(rounds[1]["retrieved_evidence"])
        self.assertEqual(rounds[2]["retrieved_evidence"][0]["type"], "failure")
        self.assertEqual([len(batch) for batch in calls], [21, 2, 2])
        self.assertTrue((self.root / "Memory/progressive/EPF/NP/db_OT_24_4.json").exists())

    def test_etth_uses_past_load_without_future_observations(self):
        etth = self.data.drop(columns=["Wind forecast"]).rename(columns={"load": "HUFL"})
        etth.loc[160:163, "HUFL"] = 7777777
        etth.to_csv(self.root / "datasets/ETTh1.csv", index=False)
        model = Model(4)
        with patch.dict(os.environ, {}, clear=True):
            result = run_progressive_sample(
                "ETTh1", "OT", 24, 4, 0, "unused", domain="ETTh",
                repo_root=self.root, model=model, memory=Memory(),
            )
        self.assertEqual(result["known_future_covariates"], [])
        self.assertIn("HUFL", result["initial_state"]["context_summary"])
        self.assertNotIn("7777777", "\n".join(model.prompts))

    def test_incomplete_test_window_is_rejected(self):
        with self.assertRaises(IndexError):
            run_progressive_sample(
                "NP", "OT", 24, 4, 2, "unused", domain="EPF",
                repo_root=self.root, model=Model(4), memory=Memory(),
            )

    def test_precomputed_base_requires_exact_history_alignment(self):
        folder = self.root / "SmallModelPred/NP"
        folder.mkdir(parents=True)
        np.save(folder / "pred.npy", np.array([[1., 2., 3., 4.]]))
        with self.assertRaises(ValueError):
            _load_base_forecast(self.root, "NP", 0, [2., 3.], 4)
        np.save(folder / "history.npy", np.array([[2., 4.]]))
        with self.assertRaises(ValueError):
            _load_base_forecast(self.root, "NP", 0, [2., 3.], 4)
        np.save(folder / "history.npy", np.array([[2., 3.]]))
        values, source = _load_base_forecast(self.root, "NP", 0, [2., 3.], 4)
        self.assertEqual(values, [1., 2., 3., 4.])
        self.assertEqual(source, "precomputed_small_model")


if __name__ == "__main__":
    unittest.main()
