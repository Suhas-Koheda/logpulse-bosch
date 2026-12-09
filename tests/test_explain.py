"""Explanation tests with a mocked LangGraph advisor; no network."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from logpulse.core import describe, explain, llm

EVENTS = [
    {"event_id": "src:f:1", "ts": 100, "template_id": "T0001"},
    {"event_id": "src:f:2", "ts": 100, "template_id": "T0002"},
    {"event_id": "src:f:3", "ts": 101, "template_id": "T0001"},
    {"event_id": "src:f:4", "ts": 104, "template_id": "T0009"},
]
TEMPLATES = {
    "T0001": {"template_id": "T0001", "text": "start <NUM>", "description": ""},
    "T0002": {"template_id": "T0002", "text": "allocate <NUM>", "description": "allocates a unit"},
    "T0009": {"template_id": "T0009", "text": "write failed <NUM>", "description": ""},
}
ENTITY = {"entity_id": "u1", "start_ts": 100, "entity_type": "unit"}
MODEL = {"model": "full", "probability": 0.97, "risk": "High"}


def advisor_output(**overrides):
    output = {
        "verdict": "anomalous",
        "explanation": "The sequence stops after the second event.",
        "cited_event_ids": ["src:f:4"],
        "correlation_reason": "No related incident group was found.",
        "recommended_action": "Review the cited event and check whether later steps failed.",
        "recommendation_reason": "The cited event is present in this entity.",
        "recommendation_confidence": 0.5,
        "expected_impact": "Focused review can identify the next check.",
    }
    output.update(overrides)
    return output


def call(**kw):
    args = {
        "entity": ENTITY,
        "events": EVENTS,
        "templates": TEMPLATES,
        "top_features": [{"feature": "nn_missing", "value": 3.0, "contribution": 1.2}],
        "tree_branch": ["nn_missing = 3 > 0.5", "leaf: 10 training entities"],
        "nearest_normal": {"T0001": 3, "T0002": 1, "T0003": 3},
        "model_info": MODEL,
        "fallback_reason": "full: probability 0.97 (High).",
    }
    args.update(kw)
    return explain.explain_entity(**args)


def patched_advisor(side_effect):
    return mock.patch("logpulse.agents.graph.run_advisor_graph", side_effect=side_effect)


class ExplainTests(unittest.TestCase):
    def test_no_llm_path_falls_back(self):
        with mock.patch.object(llm, "is_enabled", return_value=False):
            result = call()
        self.assertEqual(result["source"], "template")
        self.assertEqual(result["explanation"], "full: probability 0.97 (High).")
        self.assertIn("disabled", result["note"])

    def test_schema_invalid_falls_back(self):
        with (
            mock.patch.object(llm, "is_enabled", return_value=True),
            patched_advisor(llm.LLMInvalidOutput("invalid twice")),
        ):
            result = call()
        self.assertEqual(result["source"], "template")
        self.assertIn("LLMInvalidOutput", result["note"])

    def test_bad_citation_retries_then_falls_back(self):
        bad = advisor_output(cited_event_ids=["src:f:99"])
        with mock.patch.object(llm, "is_enabled", return_value=True), patched_advisor([bad, bad]) as advisor:
            result = call()
        self.assertEqual(advisor.call_count, 2)  # one corrective retry
        correction = advisor.call_args_list[1].kwargs["messages"][-1]["content"]
        self.assertIn("src:f:99", correction)
        self.assertEqual(result["source"], "template")
        self.assertIn("not found", result["note"])

    def test_bad_citation_corrected_on_retry(self):
        bad = advisor_output(cited_event_ids=["nope"])
        good = advisor_output(cited_event_ids=["src:f:4"])
        with mock.patch.object(llm, "is_enabled", return_value=True), patched_advisor([bad, good]):
            result = call()
        self.assertEqual(result["source"], "llm")
        self.assertEqual(result["cited_event_ids"], ["src:f:4"])

    def test_output_never_carries_probability_or_risk(self):
        good = advisor_output(
            verdict="normal", explanation="Looks like the normal sequence.", cited_event_ids=["src:f:1"]
        )
        with mock.patch.object(llm, "is_enabled", return_value=True), patched_advisor([good]):
            result = call()
        self.assertEqual(result["source"], "llm")
        self.assertNotIn("probability", result)
        self.assertNotIn("risk", result)

    def test_prompt_contents(self):
        messages, context_data = explain.build_messages(
            ENTITY,
            explain.rle(EVENTS),
            TEMPLATES,
            [{"feature": "nn_missing", "value": 3.0, "contribution": 1.2}],
            ["nn_missing = 3 > 0.5"],
            {"T0001": 3, "T0002": 1, "T0003": 3},
            MODEL,
            return_context=True,
        )
        evidence = llm.untrusted(context_data["evidence"], "event_sequence")
        self.assertIn(llm.SYSTEM_GUARD[:40], messages[0]["content"])
        self.assertIn("<<<DATA", evidence)  # log text is delimited untrusted data
        self.assertIn("T0001 x1", evidence)  # run-length compressed sequence
        self.assertIn(
            "MISSING vs nearest normal: T0001 expected 3, got 2; T0003 expected 3, got 0", context_data["evidence"]
        )
        self.assertIn("EXTRA vs nearest normal: T0009 expected 0, got 1", context_data["evidence"])
        self.assertNotIn("T0042", context_data["evidence"])  # only templates involved are described

    def test_description_cache_fallback(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(describe, "canonical_dir", lambda ds: Path(directory) / ds),
            mock.patch.object(llm, "is_enabled", return_value=True),
            mock.patch.object(
                describe,
                "_describe_batch",
                return_value={"T0001": "a unit starts", "T0009": "a write failed"},
            ),
        ):
            result = describe.describe_to_cache("demo", list(TEMPLATES.values()))
            self.assertEqual(result["described"], 2)
            out = explain.with_descriptions("demo", TEMPLATES)
            self.assertEqual(out["T0001"]["description"], "a unit starts")
            self.assertEqual(out["T0002"]["description"], "allocates a unit")  # bundle description wins
            changed = dict(TEMPLATES, T0009={"template_id": "T0009", "text": "different text", "description": ""})
            self.assertEqual(explain.with_descriptions("demo", changed)["T0009"]["description"], "")
            cache_file = Path(directory) / "demo" / "template_descriptions.json"
            self.assertTrue(json.loads(cache_file.read_text()))


if __name__ == "__main__":
    unittest.main()
