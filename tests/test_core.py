"""Acceptance tests for the generic detector (logpulse/core), on synthetic data in a temporary root.

Run: .venv/bin/python -m unittest tests.test_core -v      (~1-2 minutes: four small onboardings)
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

os.environ["LLM_PROVIDER"] = "none"  # tests never call a real provider

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures import synth

from logpulse.core import drift, explain, labels, llm, paths, query, train
from logpulse.core import onboard as OB
from logpulse.core.features import FeatureSpec

CORE = Path(__file__).resolve().parents[1] / "logpulse" / "core"
_REAL_ROOT = paths.ROOT
TMP = None
SESS = WIN = None


def quiet(*a, **k):
    pass


def setUpModule():
    global TMP, SESS, WIN
    TMP = Path(tempfile.mkdtemp(prefix="logpulse_test_"))
    paths.ROOT = TMP  # nothing below touches the real data/ or bundles/
    SESS = synth.make_session(TMP)
    WIN = synth.make_window(TMP)
    for raw, prof in (SESS, WIN):
        OB.onboard(raw, prof, log=quiet)


def tearDownModule():
    paths.ROOT = _REAL_ROOT
    shutil.rmtree(TMP, ignore_errors=True)


def _bundle_dir(prof_path, raw):
    from logpulse.core import profile as P

    prof = P.load(prof_path)
    b, _fp, _ = OB.find_bundle(prof["dataset"], raw, prof)
    return b


class Acceptance(unittest.TestCase):
    # 1. one command onboards a dataset from a path and writes a bundle
    def test_1_onboard_writes_bundle(self):
        b = _bundle_dir(SESS[1], SESS[0])
        self.assertIsNotNone(b)
        for f in [
            "manifest.json",
            "profile.json",
            "templates.json",
            "templater.pkl",
            "feature_stats.json",
            "metrics.json",
            "metrics_test.json",
        ]:
            self.assertTrue((b / f).exists(), f)
        self.assertTrue(list((b / "models").glob("*.lgb.txt")))
        self.assertTrue(list((b / "trees").glob("*.txt")))
        self.assertTrue(str(b).startswith(str(TMP)))

    # 2. the same code onboards a second source with only a different profile (window mode, line-level labels)
    def test_2_window_mode_onboards(self):
        b = _bundle_dir(WIN[1], WIN[0])
        self.assertIsNotNone(b)
        import json

        man = json.loads((b / "manifest.json").read_text())
        self.assertEqual(man["grouping_mode"], "window")
        self.assertIn("full", [m["name"] for m in man["plan"]])
        r = query.run_query(WIN[1], t_from="2024-03-03 00:00:00", t_to="2024-03-03 06:00:00", use_llm=False, limit=5)
        self.assertGreater(r["selected"], 0)

    # 3. the core package names no dataset, no template codes and no source-only fields
    def test_3_core_has_no_dataset_terms(self):
        bad_ci = re.compile(r"hdfs|bgl|openstack|blk_|\bblocks?\b|datanode|namenode|replica", re.I)
        ecode = re.compile(r"\bE[0-9]{1,2}\b")
        hits = []
        for p in sorted(CORE.glob("*.py")):
            for i, line in enumerate(p.read_text().splitlines(), 1):
                if bad_ci.search(line) or ecode.search(line):
                    hits.append(f"{p.name}:{i}: {line.strip()[:100]}")
        self.assertEqual(hits, [], "\n".join(hits))

    # 4. a second query loads the bundle and trains nothing
    def test_4_query_trains_nothing(self):
        boom = mock.Mock(side_effect=AssertionError("training or onboarding was called during a query"))
        with (
            mock.patch.object(train, "fit_model", boom),
            mock.patch.object(OB, "onboard", boom),
            mock.patch.object(FeatureSpec, "fit", boom),
        ):
            r1 = query.run_query(
                SESS[1], t_from="2024-03-03 00:00:00", t_to="2024-03-03 12:00:00", use_llm=False, limit=5
            )
            r2 = query.run_query(
                SESS[1], t_from="2024-03-03 00:00:00", t_to="2024-03-03 12:00:00", use_llm=False, limit=5
            )
        self.assertFalse(r1["trained_anything"])
        self.assertEqual(r1["fingerprint"], r2["fingerprint"])
        self.assertGreater(r1["selected"], 0)
        boom.assert_not_called()
        e = r1["entities"][0]
        for m in e["models"].values():
            self.assertIn(m["risk"], {"High", "Medium", "Low"})
            self.assertTrue(0.0 <= m["probability"] <= 1.0)
            self.assertTrue(m["tree_branch"])

    # 5. a changed fingerprint forces onboarding; an unchanged one does not
    def test_5_fingerprint(self):
        src_raw, src_prof = SESS
        d = TMP / "raw" / "fp_copy"
        d.mkdir(parents=True, exist_ok=True)
        raw = d / "app.log"
        shutil.copy(src_raw, raw)
        import json

        prof = json.loads(Path(src_prof).read_text())
        prof["dataset"], prof["default_raw_path"] = "synth_fp", str(raw)
        pp = TMP / "profiles" / "synth_fp.json"
        pp.write_text(json.dumps(prof))
        self.assertEqual(OB.onboard(raw, pp, log=quiet)["status"], "onboarded")
        self.assertEqual(OB.onboard(raw, pp, log=quiet)["status"], "reused")  # unchanged -> reuse
        st = os.stat(raw)
        os.utime(raw, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))  # file changed (mtime)
        with self.assertRaises(query.BundleMissing):
            query.load_bundle(pp)  # query never onboards
        self.assertEqual(OB.onboard(raw, pp, log=quiet)["status"], "onboarded")  # changed -> onboarding runs
        self.assertIsNotNone(query.load_bundle(pp))

    # 6. with the LLM switched off every query still returns a result (templated reasons)
    def test_6_llm_off_still_answers(self):
        with mock.patch.dict(os.environ, {"LLM_PROVIDER": "none"}):
            self.assertFalse(llm.is_enabled())
            r = query.run_query(
                SESS[1], t_from="2024-03-01 00:00:00", t_to="2024-03-04 00:00:00", use_llm=True, limit=200
            )
        self.assertEqual(len(r["entities"]), min(200, r["selected"]))
        risky = [e for e in r["entities"] if e["models"][e["lead_model"]]["risk"] != "Low"]
        self.assertTrue(risky, "expected some Medium/High entities in the synthetic data")
        for e in risky:
            self.assertEqual(e["explanation"]["source"], "template")
            self.assertTrue(e["explanation"]["explanation"])

    def test_6b_explanation_citations_are_checked(self):
        events = [
            {"event_id": "x:1", "ts": 10, "template_id": "T0001"},
            {"event_id": "x:2", "ts": 11, "template_id": "T0002"},
        ]
        args = (
            {"entity_id": "e1", "start_ts": 10},
            events,
            {},
            [],
            ["leaf"],
            {"T0001": 1},
            {"model": "full", "probability": 0.9, "risk": "High"},
            "fallback reason",
        )
        good = {
            "verdict": "anomalous",
            "explanation": "The sequence stops after the second event.",
            "cited_event_ids": ["x:2"],
            "correlation_reason": "No related incident group was found.",
            "recommended_action": "Review the cited event and check what followed.",
            "recommendation_reason": "The cited event is present in this entity.",
            "recommendation_confidence": 0.5,
            "expected_impact": "Focused review can identify the next check.",
        }
        bad = {**good, "cited_event_ids": ["x:999"]}
        with mock.patch.object(llm, "is_enabled", return_value=True):
            with mock.patch("logpulse.agents.graph.run_advisor_graph", side_effect=[bad, good]):
                r = explain.explain_entity(*args)
            self.assertEqual((r["source"], r["cited_event_ids"]), ("llm", ["x:2"]))
            with mock.patch("logpulse.agents.graph.run_advisor_graph", side_effect=[bad, bad]):
                self.assertEqual(explain.explain_entity(*args)["source"], "template")
            with mock.patch("logpulse.agents.graph.run_advisor_graph", side_effect=llm.LLMInvalidOutput("x")):
                self.assertEqual(explain.explain_entity(*args)["explanation"], "fallback reason")

    # 7. the feature builder cannot read labels
    def test_7_feature_builder_cannot_read_labels(self):
        from logpulse.core import profile as P

        ds = P.load(SESS[1])["dataset"]
        with labels.feature_context():
            with self.assertRaises(labels.LabelAccessError):
                labels.load_labels(ds)
            with self.assertRaises(labels.LabelAccessError):
                labels.targets(P.load(SESS[1]), pd.DataFrame({"entity_id": []}), None)
        self.assertIsNotNone(labels.load_labels(ds))  # outside the context it works
        tree = ast.parse((CORE / "features.py").read_text())
        imported = {(n.module, a.name) for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
        self.assertNotIn(("labels", "load_labels"), imported)
        self.assertNotIn(("labels", "targets"), imported)
        self.assertNotIn(("labels", "train_target"), imported)
        self.assertNotRegex(
            (CORE / "features.py").read_text(), r"load_labels\(|targets\(|train_target\(|labels\.parquet|label_times"
        )
        # and a label read attempted from inside a build is refused
        b = _bundle_dir(SESS[1], SESS[0])
        import joblib

        spec = joblib.load(b / "features" / "full.pkl")
        ents = pd.read_parquet(paths.ROOT / "data" / "canonical" / ds / "entities.parquet").head(5)
        with (
            mock.patch("logpulse.core.features._query", side_effect=lambda *a, **k: labels.load_labels(ds)),
            self.assertRaises(labels.LabelAccessError),
        ):
            spec.build(ds, ents)

    # point-in-time: events after the horizon do not change the features
    def test_8_point_in_time(self):
        from logpulse.core import profile as P

        prof = P.load(SESS[1])
        ds = prof["dataset"]
        b = _bundle_dir(SESS[1], SESS[0])
        import joblib

        spec = joblib.load(b / "features" / "off2.pkl")
        cdir = paths.ROOT / "data" / "canonical" / ds
        ents = pd.read_parquet(cdir / "entities.parquet")
        pick = ents[ents.split == "test"].head(50)
        X1, _names, info = spec.build(ds, pick)
        self.assertLessEqual(info["max_event_ts_minus_as_of"], 0)
        backup = {f: (cdir / f).read_bytes() for f in ["events.parquet", "event_entity.parquet"]}
        try:
            ev = pd.read_parquet(cdir / "events.parquet")
            ee = pd.read_parquet(cdir / "event_entity.parquet")
            add = []
            for k, row in enumerate(pick.itertuples()):
                add.append(
                    {
                        "event_id": f"future:{k}",
                        "seq": int(ev.seq.max()) + 1 + k,
                        "ts": int(row.start_ts) + 100,
                        "template_id": ev.template_id.iloc[0],
                        "severity_raw": "INFO",
                        "component": "x",
                        "params": [],
                        "body": "late event",
                    }
                )
            ev2 = pd.concat([ev, pd.DataFrame(add)], ignore_index=True)
            ee2 = pd.concat(
                [ee, pd.DataFrame({"event_id": [a["event_id"] for a in add], "entity_id": pick.entity_id.values})],
                ignore_index=True,
            )
            ev2.to_parquet(cdir / "events.parquet", index=False)
            ee2.to_parquet(cdir / "event_entity.parquet", index=False)
            (cdir / "entity_events.parquet").unlink(missing_ok=True)
            X2, _, _ = spec.build(ds, pick)
            self.assertEqual((X1 != X2).nnz, 0, "features changed after adding events beyond the horizon")
            spec_full = joblib.load(b / "features" / "full.pkl")  # sanity: the full-trace spec does see them
            _Xf1, _, i1 = spec_full.build(ds, pick)
            self.assertGreater(i1["events_used"], 0)
        finally:
            for f, data in backup.items():
                (cdir / f).write_bytes(data)
            (cdir / "entity_events.parquet").unlink(missing_ok=True)

    def test_9_drift_check(self):
        self.assertEqual(drift.js_divergence({"a": 1, "b": 1}, {"a": 5, "b": 5}), 0.0)
        self.assertAlmostEqual(drift.js_divergence({"a": 1}, {"b": 1}), 1.0)
        r = query.run_query(SESS[1], t_from="2024-03-01 00:00:00", t_to="2024-03-04 00:00:00", use_llm=False, limit=1)
        d = r["drift"]
        for k in ["events", "unseen_share", "js_divergence", "re_onboarding_recommended", "thresholds"]:
            self.assertIn(k, d)
        self.assertLess(d["js_divergence"], 0.2)  # same generator -> no drift
        ents = pd.DataFrame({"entity_id": r["entities"][0]["entity_id"] and [r["entities"][0]["entity_id"]]})
        tiny = drift.check(
            r["dataset"], ents, {"T9999": 1.0}, {"unseen_share": 0.05, "js_divergence": 0.2}, min_events=1
        )
        self.assertTrue(tiny["re_onboarding_recommended"])  # a distribution that shares nothing is flagged


if __name__ == "__main__":
    unittest.main(verbosity=2)
