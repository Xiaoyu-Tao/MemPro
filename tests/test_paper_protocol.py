import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from scripts.run_experiment import Settings, run_phase
from utils.experiment_protocol import paper_split
from utils.memcast_reasoning import ConfidenceFeedback, composite_similarities, run_memcast
from utils.paper_memory import build_paper_memory, require_training_memory
from utils.progressive_memory import ProgressiveMemory, prepare_memory
from utils.progressive_reasoning import run_progressive_reasoning


def belief(value, horizon, question="How should the forecast change?"):
    return {"forecast": [value] * horizon, "adjustment": "mock", "context_summary": "mock",
            "concerns": [question]}


def fake_embed(texts):
    return np.asarray([[1.0, 1.0 if "warming" in text else 0.0] for text in texts])


class PaperProtocolTests(unittest.TestCase):
    def test_boundaries_match_appendix_and_validation_targets_end_before_test(self):
        for rows, domain, expected in ((14496, "EPF", (10147, 11597)), (12240, "ETTh", (7344, 9792))):
            split = paper_split(rows, domain, tuning=True)
            self.assertEqual((split.train_end, split.test_start), expected)
            self.assertEqual(split.origins("validation", 96)[0], split.train_end)
            self.assertLessEqual(split.origins("validation", 96)[-1] + 96, split.test_start)
            self.assertEqual(split.origins("test", 96)[0], split.test_start)
        self.assertEqual(paper_split(14496, "EPF").train_end, 11597)

    def test_mempro_adds_question_bonus_without_changing_base_scores(self):
        banks = {"context": [{"id": "a", "confidence": 0.15},
                             {"id": "b", "confidence": 0.0}]}
        vectors = np.eye(2)
        def embed(texts):
            return [[0, 1] if text == "warming" else [1, 1] for text in texts]
        memory = ProgressiveMemory(banks, {"context_vectors": vectors}, embed, "mock")
        sample = {"history": [1, 2], "context_summary": "steady"}
        base = memory.retrieve("context", sample, [], 2)
        bonus = memory.retrieve("context", sample, ["warming"], 2)
        self.assertEqual(base[0]["id"], "a")
        self.assertEqual(bonus[0]["id"], "b")
        self.assertEqual({entry["id"]: entry["base_score"] for entry in base},
                         {entry["id"]: entry["base_score"] for entry in bonus})
        self.assertTrue(all(entry["question_bonus"] == 0 for entry in base))

    def test_fixed_retrieval_changes_queries_only_and_removal_skips_a_source(self):
        class Memory:
            def __init__(self):
                self.calls = []

            def retrieve(self, source, sample, questions, k):
                self.calls.append((source, list(questions), k))
                return []

        sample = {"history": [1, 2], "pred_window": 2, "domain": "ETTh", "data_name": "demo", "attr": "OT"}
        model = lambda _: (None, json.dumps(belief(3, 2)))
        for fixed in (False, True):
            memory = Memory()
            result = run_progressive_reasoning(
                model=model, base_forecast=[2, 2], base_prompt="forecast", memory=memory,
                sample=sample, fixed_retrieval=fixed, disabled_sources={"pattern"},
            )
            calls = memory.calls
            self.assertEqual([call[0] for call in calls], ["prior", "context", "wisdom", "law"])
            self.assertEqual(calls[0][1], [])
            self.assertEqual([bool(call[1]) for call in calls[1:]], [not fixed] * 3)
            self.assertEqual(result["fixed_order_reasoning_rounds"][2]["input_state"]["concerns"],
                             ["How should the forecast change?"])

    def test_ma_feedback_is_delayed_and_only_rewards_strict_improvement(self):
        feedback = ConfidenceFeedback()
        actual = [0, 0, 0, 10, 10, 10]
        feedback.add(3, [10, 10], [0, 0], ["a", "a"], 2)
        feedback.observe_until(4, actual)
        self.assertEqual(feedback.scores, {})
        feedback.observe_until(5, actual)
        self.assertEqual(feedback.scores, {"a": 0.01})
        feedback.add(5, [10], [10], ["b"], 1)
        feedback.observe_until(6, actual)
        self.assertNotIn("b", feedback.scores)

    def test_composite_dtw_known_distance(self):
        scores = composite_similarities([0, 1, 2], [[0, 1, 2], [0, 1, 3]], weight=0, gamma=1)
        np.testing.assert_allclose(scores, [1, np.exp(-1)])

    def test_memcast_keeps_least_violating_candidate_after_three_reflections(self):
        class Memory:
            banks = {"pattern": [], "wisdom": [], "law": []}
            arrays = {"training_indices": [0], "training_histories": [[1, 2]]}

            def select_laws(self, *_):
                return [{"id": "low", "kind": "range", "min": 0},
                        {"id": "high", "kind": "range", "max": 5}]

        outputs = iter(([4, 9], [-1, 9], [-1, 9], [-1, 9]))
        def model(_):
            payload = belief(0, 2)
            payload["forecast"] = next(outputs)
            return None, json.dumps(payload)
        result = run_memcast(
            model=model, prompt="predict", sample={"history": [1, 2], "pred_window": 2},
            memory=Memory(), feedback={}, trajectories=1,
        )
        self.assertEqual(len(result["reflections"]), 3)
        self.assertEqual(result["parsed_prediction"], [4, 9])

    def test_offline_build_validate_and_test_share_training_memory(self):
        frame = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=240, freq="h").astype(str),
            "OT": np.arange(240, dtype=float),
            "Wind forecast": np.zeros(240),
        })
        split = paper_split(len(frame), "EPF", tuning=True)
        training = frame.iloc[:split.train_end]
        spec = ("EPF", "OT", 24, 4)

        def model(prompt):
            if "Return a JSON array of laws" in prompt:
                return None, json.dumps([{"kind": "range", "min": 0, "text": "Non-negative in this fixture."}])
            if "Distill a reusable" in prompt:
                return None, json.dumps({"data_pattern": "steady increase", "wisdom": {"experience": "follow trend"}})
            if "Merge matching" in prompt:
                return None, json.dumps({"experience": "follow trend"})
            return None, json.dumps(belief(1.0, 4))

        with TemporaryDirectory() as temp:
            root = Path(temp)
            report = build_paper_memory(
                training=training, model=model, root=root, domain="EPF", dataset="NP", attr="OT",
                look_back=24, horizon=4,
            )
            self.assertEqual(report["train_rows"], split.train_end)
            require_training_memory(root, "EPF", "NP", training)
            with self.assertRaises(ValueError):
                require_training_memory(root, "EPF", "NP", frame.iloc[:split.test_start])
            memory = prepare_memory(
                domain="EPF", data_name="NP", attr="OT", look_back=24, pred_window=4,
                training_data=training, covariate_columns=["Wind forecast"], repo_root=root, api_key="",
                embedder=fake_embed, embedding_identity="mock",
            )
            args = SimpleNamespace(
                samples=1, method="mempro", dataset="NP", artifacts=root, allow_seasonal_naive=True,
                fixed_retrieval=False, without=[], retrieval_order="progressive",
            )
            for phase in ("validation", "test"):
                metrics = run_phase(
                    args=args, data=frame, split=split, phase=phase, dataset_spec=spec, settings=Settings(),
                    memory=memory, model=model, output=root / phase,
                )
                self.assertEqual(metrics["errors"][0]["origin"], split.bounds(phase)[0])
                trace = next((root / phase / "trajectories").glob("*.json"))
                recorded = json.loads(trace.read_text())[0]
                self.assertEqual(recorded["train_cutoff"], split.train_end)
                self.assertEqual(recorded["phase"], phase)
