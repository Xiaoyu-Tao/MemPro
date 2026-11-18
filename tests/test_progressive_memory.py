import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from utils.progressive_memory import (
    _READY, prepare_memory, seasonal_naive, summarize_context,
)


class Embeddings:
    def __init__(self):
        self.calls = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        vectors = []
        for text in texts:
            # A deterministic injectable semantic backend, never used in production.
            if "wind-high" in text or "wind; past: mean=9," in text:
                vectors.append([1., 0., 0.])
            elif "avoid-spike" in text:
                vectors.append([0., 1., 0.])
            else:
                vectors.append([0., 0., 1.])
        return np.asarray(vectors)


class ProgressiveMemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = pd.DataFrame({
            "OT": np.arange(96, dtype=float),
            "wind": np.repeat([1., 9., 1., 9.], 24),
            "load forecast": np.repeat([2., 3., 4., 5.], 24),
        })
        self.embed = Embeddings()
        self.kw = dict(domain="EPF", data_name="NP", attr="OT", look_back=24,
                       pred_window=24, training_data=self.data,
                       covariate_columns=["wind", "load forecast"], api_key="unused",
                       repo_root=self.root, embedder=self.embed, embedding_identity="test-v1")

    def tearDown(self):
        _READY.clear()
        self.temp.cleanup()

    def add_summary(self, index=2, summary=None):
        if summary is None:
            summary = {"bad_cases_distilled": [{"file_index": index, "file_attr": "OT",
                        "file_look_back": 24, "file_pred_window": 24,
                        "distilled": [{"when_to_use": "avoid-spike", "failure_analysis": "Overreacted",
                                       "preventative_rule": "Preserve background trend"}]}]}
        path = self.root / f"summary_{index}.json"
        path.write_text(json.dumps(summary))
        meta = self.root / "Memory/cases/EPF/vector_db/NP/db_OT_24_24.json"
        meta.parent.mkdir(parents=True, exist_ok=True)
        old = json.loads(meta.read_text()) if meta.exists() else {"entries": []}
        old["entries"].append({"id": f"NP:OT:24:24:{index}", "summary_file": str(path), "confidence": .8})
        meta.write_text(json.dumps(old))

    def test_training_windows_only_and_known_future_columns(self):
        memory = prepare_memory(**self.kw)
        self.assertEqual(len(memory.banks["pattern"]), 3)
        self.assertEqual([e["index"] for e in memory.banks["context"]], [0, 1, 2])
        first = memory.banks["context"][0]["text"]
        self.assertIn("load forecast; known future:", first)
        self.assertNotIn("wind; known future:", first)
        self.assertNotIn("OT; past:", first)
        self.assertEqual(memory.banks["wisdom"], [])
        self.assertEqual(memory.banks["prior"][0]["forecaster"], "seasonal_naive")
        self.assertTrue(0 < memory.banks["prior"][0]["confidence"] <= 1)

    def test_context_and_wisdom_are_independent_full_bank_searches(self):
        self.add_summary()
        memory = prepare_memory(**self.kw)
        sample = {"history": self.data.OT[:24].tolist()}
        pattern = memory.search_pattern(sample, 1)[0]
        context = memory.search_context("wind-high", 1)[0]
        wisdom = memory.search_wisdom("avoid-spike", 1)[0]
        self.assertEqual(pattern["index"], 0)
        self.assertEqual(context["index"], 1)
        self.assertEqual(wisdom["index"], 2)
        self.assertEqual(wisdom["type"], "failure")
        self.assertIn("when_to_use", wisdom["text"])

    def test_excludes_nontraining_or_wrong_scope_wisdom(self):
        self.add_summary(index=3)  # No complete horizon for index 3 in the supplied training partition.
        self.add_summary(index=1, summary={"good_cases_distilled": [
            {"file_index": 99, "distilled": [{"experience": "TEST LEAK"}]},
            {"file_index": 1, "file_attr": "OTHER", "distilled": [{"experience": "WRONG TARGET"}]},
        ]})
        self.assertEqual(prepare_memory(**self.kw).banks["wisdom"], [])

    def test_cache_reuses_vectors_but_invalidates_backend_and_training_changes(self):
        prepare_memory(**self.kw)
        self.assertEqual(len(self.embed.calls), 1)
        _READY.clear()  # Exercise on-disk reuse, not just in-process memoization.
        memory = prepare_memory(**self.kw)
        self.assertEqual(len(self.embed.calls), 1)
        self.assertEqual(memory.embedding_identity, "test-v1")
        prepare_memory(**dict(self.kw, embedding_identity="test-v2"))
        self.assertEqual(len(self.embed.calls), 2)
        self.data.loc[0, "wind"] = 11
        prepare_memory(**self.kw)
        self.assertEqual(len(self.embed.calls), 3)

    def test_exported_prior_requires_history_alignment(self):
        path = self.root / "SmallModelPred/NP"
        path.mkdir(parents=True)
        np.save(path / "train_history.npy", np.array([self.data.OT[:24]]))
        np.save(path / "train_pred.npy", np.array([np.arange(24, 48)]))
        memory = prepare_memory(**self.kw)
        self.assertEqual(memory.banks["prior"][0]["forecaster"], "exported_base_model")
        self.assertEqual(memory.banks["prior"][0]["confidence"], 1.)
        np.save(path / "train_history.npy", np.zeros((1, 24)))
        with self.assertRaisesRegex(ValueError, "alignment"):
            prepare_memory(**self.kw)

    def test_laws_filter_applicability_and_do_not_assume_positive_prices(self):
        path = self.root / "Memory/laws/EPF/NP.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"laws": [
            {"id": "price-range", "kind": "range", "min": -100, "max": 500, "attr": "OT"},
            {"id": "other-target", "kind": "range", "min": 0, "attr": "OTHER"},
        ]}))
        memory = prepare_memory(**self.kw)
        rules = memory.select_laws({"domain": "EPF", "data_name": "NP", "attr": "OT", "pred_window": 24}, {})
        self.assertEqual([r["id"] for r in rules], ["length", "finite", "price-range"])
        self.assertEqual(rules[-1]["min"], -100)

    def test_invalid_law_configuration_is_rejected(self):
        path = self.root / "Memory/laws/EPF/NP.json"
        path.parent.mkdir(parents=True)
        for rule in (
            {"kind": "range", "min": 100, "max": 10},
            {"kind": "range", "max": float("nan")},
            {"kind": "boundary", "value": -1},
            {"kind": "length", "value": 10},
        ):
            path.write_text(json.dumps([rule]))
            with self.assertRaises(ValueError):
                prepare_memory(**self.kw)

    def test_incomplete_cache_is_rebuilt_and_confidence_is_finite(self):
        self.add_summary()
        path = self.root / "Memory/cases/EPF/vector_db/NP/db_OT_24_24.json"
        metadata = json.loads(path.read_text())
        metadata["entries"][0]["confidence"] = float("nan")
        path.write_text(json.dumps(metadata))
        memory = prepare_memory(**self.kw)
        self.assertEqual(memory.banks["wisdom"][0]["confidence"], 0)
        _READY.clear()
        cache = self.root / "Memory/progressive/EPF/NP/db_OT_24_24.json"
        cache.write_text('{"fingerprint":')
        memory = prepare_memory(**self.kw)
        self.assertEqual(len(self.embed.calls), 2)
        self.assertEqual(len(memory.banks["pattern"]), 3)

    def test_backend_dimension_failure_does_not_fallback(self):
        memory = prepare_memory(**self.kw)
        memory.embedder = lambda texts: np.ones((len(texts), 7))
        with self.assertRaisesRegex(ValueError, "dimension"):
            memory.search_context("wind-high")
        with self.assertRaisesRegex(ValueError, "embedding_identity"):
            prepare_memory(**dict(self.kw, embedding_identity=None))

    def test_summary_and_fallback_forecast(self):
        past = self.data[:24]
        future = self.data[24:48][["load forecast"]]
        text = summarize_context(past, future, domain="EPF", data_name="NP", attr="OT",
                                 covariate_columns=["OT", "wind", "load forecast"])
        self.assertIn("mean change=1.0", text)
        self.assertNotIn("OT; past", text)
        self.assertEqual(seasonal_naive([1, 2, 3], 5), [1, 2, 3, 1, 2])
        with self.assertRaises(ValueError):
            seasonal_naive([float("nan")], 3)


if __name__ == "__main__":
    unittest.main()
