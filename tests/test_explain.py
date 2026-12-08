"""Explanation tests with a mocked LLM (no network).

  .venv/bin/python -m unittest tests.test_explain -v
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from logpulse.core import describe, explain, llm

EVENTS = [{"event_id": "src:f:1", "ts": 100, "template_id": "T0001"},
          {"event_id": "src:f:2", "ts": 100, "template_id": "T0002"},
          {"event_id": "src:f:3", "ts": 101, "template_id": "T0001"},
          {"event_id": "src:f:4", "ts": 104, "template_id": "T0009"}]
TEMPLATES = {"T0001": {"template_id": "T0001", "text": "start <NUM>", "description": ""},
             "T0002": {"template_id": "T0002", "text": "allocate <NUM>", "description": "allocates a unit"},
             "T0009": {"template_id": "T0009", "text": "write failed <NUM>", "description": ""}}
ENTITY = {"entity_id": "u1", "start_ts": 100, "entity_type": "unit"}
MODEL = {"model": "full", "probability": 0.97, "risk": "High"}


def call(**kw):
    args = dict(entity=ENTITY, events=EVENTS, templates=TEMPLATES, top_features=[{"feature": "nn_missing", "value": 3.0, "contribution": 1.2}],
                tree_branch=["nn_missing = 3 > 0.5", "leaf: 10 training entities"], nearest_normal={"T0001": 3, "T0002": 1, "T0003": 3},
                model_info=MODEL, fallback_reason="full: probability 0.97 (High).")
    args.update(kw)
    return explain.explain_entity(**args)


class ExplainTests(unittest.TestCase):
    def test_no_llm_path_falls_back(self):
        with mock.patch.object(llm, "is_enabled", return_value=False):
            r = call()
        self.assertEqual(r["source"], "template")
        self.assertEqual(r["explanation"], "full: probability 0.97 (High).")
        self.assertIn("disabled", r["note"])

    def test_schema_invalid_falls_back(self):
        with mock.patch.object(llm, "is_enabled", return_value=True), \
             mock.patch.object(llm, "complete_json", side_effect=llm.LLMInvalidOutput("invalid twice")):
            r = call()
        self.assertEqual(r["source"], "template")
        self.assertIn("LLMInvalidOutput", r["note"])

    def test_bad_citation_retries_then_falls_back(self):
        bad = {"verdict": "anomalous", "explanation": "the write failed after two starts", "cited_event_ids": ["src:f:99"]}
        with mock.patch.object(llm, "is_enabled", return_value=True), \
             mock.patch.object(llm, "complete_json", return_value=bad) as cj:
            r = call()
        self.assertEqual(cj.call_count, 2)                          # one corrective retry
        self.assertIn("src:f:99", cj.call_args_list[1].args[0][-1]["content"])
        self.assertEqual(r["source"], "template")
        self.assertIn("not found", r["note"])

    def test_bad_citation_corrected_on_retry(self):
        bad = {"verdict": "anomalous", "explanation": "the write failed after two starts", "cited_event_ids": ["nope"]}
        good = {"verdict": "anomalous", "explanation": "the write failed after two starts", "cited_event_ids": ["src:f:4"]}
        with mock.patch.object(llm, "is_enabled", return_value=True), \
             mock.patch.object(llm, "complete_json", side_effect=[bad, good]):
            r = call()
        self.assertEqual(r["source"], "llm")
        self.assertEqual(r["cited_event_ids"], ["src:f:4"])

    def test_output_never_carries_probability_or_risk(self):
        good = {"verdict": "normal", "explanation": "looks like the normal sequence", "cited_event_ids": ["src:f:1"]}
        with mock.patch.object(llm, "is_enabled", return_value=True), mock.patch.object(llm, "complete_json", return_value=good):
            r = call()
        self.assertEqual(r["source"], "llm")
        self.assertNotIn("probability", r)
        self.assertNotIn("risk", r)

    def test_prompt_contents(self):
        msgs = explain.build_messages(ENTITY, explain.rle(EVENTS), TEMPLATES, [{"feature": "nn_missing", "value": 3.0, "contribution": 1.2}],
                                      ["nn_missing = 3 > 0.5"], {"T0001": 3, "T0002": 1, "T0003": 3}, MODEL)
        user = msgs[1]["content"]
        self.assertIn("<<<DATA", user)                                       # log text is delimited untrusted data
        self.assertIn("T0001 x1", user)                                      # run-length compressed sequence
        self.assertIn("MISSING vs nearest normal: T0001 expected 3, got 2; T0003 expected 3, got 0", user)
        self.assertIn("EXTRA vs nearest normal: T0009 expected 0, got 1", user)
        self.assertNotIn("T0042", user)                                     # only templates involved are described
        self.assertIn(llm.SYSTEM_GUARD[:40], msgs[0]["content"])

    def test_description_cache_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(describe, "canonical_dir", lambda ds: Path(d) / ds), \
                 mock.patch.object(llm, "is_enabled", return_value=True), \
                 mock.patch.object(describe, "_describe_batch", return_value={"T0001": "a unit starts", "T0009": "a write failed"}):
                r = describe.describe_to_cache("demo", list(TEMPLATES.values()))
                self.assertEqual(r["described"], 2)                         # T0002 needed no description? it has none cached
                out = explain.with_descriptions("demo", TEMPLATES)
                self.assertEqual(out["T0001"]["description"], "a unit starts")
                self.assertEqual(out["T0002"]["description"], "allocates a unit")      # bundle description wins
                changed = dict(TEMPLATES, T0009={"template_id": "T0009", "text": "different text", "description": ""})
                self.assertEqual(explain.with_descriptions("demo", changed)["T0009"]["description"], "")  # text mismatch: not used
                self.assertTrue(json.loads((Path(d) / "demo" / "template_descriptions.json").read_text()))


if __name__ == "__main__":
    unittest.main()
