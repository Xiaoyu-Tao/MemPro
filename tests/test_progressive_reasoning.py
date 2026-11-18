import copy
import json
import math
import unittest

from utils.progressive_reasoning import (
    parse_belief,
    run_progressive_reasoning,
    verify_forecast,
)


SAMPLE = {
    "domain": "EPF", "data_name": "NP", "attr": "OT",
    "look_back": 4, "pred_window": 2, "history": [1.0, 2.0, 1.0, 2.0],
    "context_summary": "Region NP; known wind forecast increases; load remains stable.",
}


def belief(values, adjustment="Kept the forecast.", concerns=None):
    return {
        "forecast": values,
        "adjustment": adjustment,
        "context_summary": "Wind increases; load is stable.",
        "concerns": concerns or [],
    }


class FakeMemory:
    def __init__(self, laws=None):
        self.laws = laws or []
        self.queries = []

    @staticmethod
    def evidence(item_id, text="evidence"):
        return [{"id": item_id, "text": text, "similarity": 0.9, "confidence": 0.75}]

    def search_pattern(self, sample, k):
        return self.evidence("pattern-1")

    def search_prior(self, sample, k):
        return self.evidence("prior-2")

    def search_context(self, query, k):
        self.queries.append(("context", query))
        return self.evidence("context-wind" if "increased wind" in query else "context-stale")

    def search_wisdom(self, query, k):
        self.queries.append(("wisdom", query))
        return self.evidence("wisdom-overcorrection" if "overcorrecting" in query else "wisdom-stale")

    def select_laws(self, sample, state):
        return copy.deepcopy(self.laws)


class FakeModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        response = self.responses.pop(0)
        return None, response if isinstance(response, str) else json.dumps(response)


class ProgressiveReasoningTests(unittest.TestCase):
    def run_engine(self, responses, memory=None, base=None):
        model = FakeModel(responses)
        result = run_progressive_reasoning(
            model=model, memory=memory or FakeMemory(), sample=copy.deepcopy(SAMPLE),
            base_forecast=base if base is not None else [2.0, 3.0],
            base_prompt="Target history only.",
        )
        return result, model

    def test_state_changes_drive_independent_queries_and_keep_anchor(self):
        memory = FakeMemory()
        base = [2.0, 3.0]
        result, model = self.run_engine([
            belief([3, 4], "Limited rise.", ["Does increased wind invalidate the rise?"]),
            belief([2, 3], "Lowered first period.", ["Risk of overcorrecting the second period."]),
            belief([2, 3.5], "Restricted adjustment to the first period."),
        ], memory, base)
        rounds = result["fixed_order_reasoning_rounds"]
        self.assertEqual(len(model.prompts), 3)
        self.assertEqual([r["stage"] for r in rounds], ["prior_pattern", "context", "wisdom", "law"])
        self.assertEqual([e["id"] for e in rounds[0]["retrieved_evidence"]], ["prior-2", "pattern-1"])
        self.assertEqual(rounds[1]["retrieved_evidence"][0]["id"], "context-wind")
        self.assertEqual(rounds[2]["retrieved_evidence"][0]["id"], "wisdom-overcorrection")
        self.assertIn("first=2", memory.queries[1][1])
        self.assertIn("Lowered first period.", memory.queries[1][1])
        self.assertIn('"confidence": 0.75', model.prompts[0])
        self.assertEqual(base, [2.0, 3.0])
        self.assertEqual(result["base_forecast"], base)
        self.assertEqual(result["initial_state"]["forecast"], base)
        self.assertEqual(rounds[1]["input_state"], rounds[0]["output_state"])
        self.assertEqual(rounds[2]["input_state"], rounds[1]["output_state"])
        self.assertEqual(result["parsed_prediction"], [2, 3.5])
        self.assertTrue(result["verification"]["passed"])
        self.assertFalse(result["verification"]["repair_attempted"])
        self.assertIsNone(rounds[3]["model_response"])
        self.assertEqual(len(rounds[3]["retrieved_evidence"]), 2)
        # Stored stage states do not alias one another or the final state.
        result["final_state"]["forecast"][0] = 99
        self.assertEqual(rounds[2]["output_state"]["forecast"], [2, 3.5])

    def test_law_violation_triggers_one_repair_with_specific_feedback(self):
        memory = FakeMemory([{"id": "valid_range", "kind": "range", "min": -5, "max": 5}])
        result, model = self.run_engine([
            belief([3, 4]), belief([3, 4]), belief([3, 8]), belief([3, 5], "Clipped invalid peak only."),
        ], memory)
        self.assertEqual(len(model.prompts), 4)
        self.assertIn("valid_range", model.prompts[-1])
        self.assertIn("outside [-5.0, 5.0]", model.prompts[-1])
        self.assertTrue(result["verification"]["passed"])
        self.assertTrue(result["verification"]["repair_attempted"])
        self.assertEqual(result["parsed_prediction"], [3, 5])
        self.assertEqual(result["verification"]["violations_before_repair"][0]["id"], "valid_range")

    def test_unsuccessful_repair_stops_and_records_remaining_violations(self):
        memory = FakeMemory([{"id": "cap", "kind": "range", "max": 5}])
        result, model = self.run_engine([
            belief([3, 4]), belief([3, 4]), belief([3, 8]), belief([3, 7]),
        ], memory)
        self.assertEqual(len(model.prompts), 4)
        self.assertFalse(result["verification"]["passed"])
        self.assertEqual(result["verification"]["violations"][0]["id"], "cap")

    def test_invalid_update_retains_previous_complete_prediction_and_logs_error(self):
        result, model = self.run_engine([
            belief([3, 4]), belief([2, 4]), "My prediction is 1, 2, 3, 4.",
        ])
        self.assertEqual(len(model.prompts), 3)
        self.assertEqual(result["parsed_prediction"], [2, 4])
        self.assertEqual(result["update_errors"][0]["stage"], "wisdom")
        self.assertIn("Rejected invalid wisdom", result["final_state"]["concerns"][-1])

    def test_invalid_repair_is_not_padded_or_accepted(self):
        memory = FakeMemory([{"id": "cap", "kind": "range", "max": 5}])
        result, model = self.run_engine([
            belief([3, 4]), belief([3, 4]), belief([3, 8]), belief([3]),
        ], memory)
        self.assertEqual(len(model.prompts), 4)
        self.assertEqual(result["parsed_prediction"], [3, 8])
        self.assertFalse(result["verification"]["passed"])
        self.assertIn("exactly 2", result["verification"]["repair_error"])

    def test_negative_electricity_prices_are_not_prohibited(self):
        result, model = self.run_engine([belief([-2, -3])] * 3, base=[-1, -2])
        self.assertEqual(len(model.prompts), 3)
        self.assertTrue(result["verification"]["passed"])
        self.assertEqual(result["parsed_prediction"], [-2, -3])

    def test_structured_parser_rejects_wrong_length_nonfinite_and_coercion(self):
        for values in ([1], [1, 2, 3], [1, math.nan], [1, math.inf], [1, "2"], [True, 2]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                parse_belief(json.dumps(belief(values)), 2)
        with self.assertRaises(ValueError):
            parse_belief(json.dumps({"forecast": [1, 2]}), 2)
        state = belief([1, 2])
        self.assertEqual(parse_belief("```json\n" + json.dumps(state) + "\n```", 2), state)

    def test_bad_base_fails_before_model_or_retrieval(self):
        for base in ([], [1], [1, 2, 3], [1, math.nan]):
            with self.subTest(base=base), self.assertRaises(ValueError):
                self.run_engine([], base=base)

    def test_invalid_sample_horizon_or_history_fails_before_model(self):
        changes = [{"pred_window": value} for value in (0, -1, True, 1.5, "2")]
        changes += [{"history": []}, {"history": [math.inf]}]
        for change in changes:
            sample = dict(SAMPLE, **change)
            model = FakeModel([])
            with self.subTest(change=change), self.assertRaises(ValueError):
                run_progressive_reasoning(
                    model=model, memory=FakeMemory(), sample=sample,
                    base_forecast=[1, 2], base_prompt="History only.",
                )
            self.assertEqual(model.prompts, [])

    def test_invalid_range_configuration_cannot_silently_pass(self):
        for config in ({}, {"min": math.nan}, {"max": math.inf}, {"min": 5, "max": 1}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                verify_forecast([1, 2], [{"kind": "range", **config}], SAMPLE)

    def test_boundary_and_change_rules_report_specific_indices(self):
        violations = verify_forecast([20, 24], [
            {"id": "smooth", "kind": "max_abs_change", "value": 2},
            {"id": "join", "kind": "boundary", "value": 4},
        ], SAMPLE)
        self.assertEqual([v["id"] for v in violations], ["smooth", "join"])
        self.assertIn("indices [1]", violations[0]["detail"])


if __name__ == "__main__":
    unittest.main()
