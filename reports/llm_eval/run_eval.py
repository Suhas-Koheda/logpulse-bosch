"""LLM explanation evaluation on HDFS Medium/High entities (evaluation code: may read labels for picking shapes).

  .venv/bin/python reports/llm_eval/run_eval.py [n=30]
Writes reports/llm_eval/explanations_eval.json and explanations_eval.md.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from logpulse.core import llm, query  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
PROFILE = str(ROOT / "profiles/hdfs_v1.json")
TRACE = ROOT / "traces" / "llm_calls.jsonl"
OUT = ROOT / "reports" / "llm_eval"


def _use_stamped_bundle_if_needed():
    """If the profile's current fingerprint has no bundle yet (e.g. the fingerprint format changed and re-onboarding is
    pending), evaluate the frozen bundle that matches the contract tables on disk. Recorded in the output."""
    try:
        query.load_bundle(PROFILE)
        return None
    except query.BundleMissing:
        stamp = json.loads((ROOT / "data/canonical/hdfs_v1/fingerprint.json").read_text())["fingerprint"]
        bdir = ROOT / "bundles/hdfs_v1" / stamp
        if not (bdir / "manifest.json").exists():
            raise
        query.find_bundle = lambda ds, raw, prof: (bdir, stamp, {})
        return str(bdir)


def trace_lines():
    return TRACE.read_text().splitlines() if TRACE.exists() else []


def pick_entities():
    """Test-period blocks of several anomaly shapes (Day 1 type codes, evaluation only), then keep Medium/High."""
    lab = pd.read_parquet(ROOT / "data/labels/hdfs_v1/labels.parquet")
    ents = pd.read_parquet(ROOT / "data/canonical/hdfs_v1/entities.parquet")[["entity_id", "split"]]
    lab = lab.merge(ents, left_on="block_id", right_on="entity_id")
    rng = np.random.default_rng(3)
    cand = []
    for t in [31, 3, 5, 0, 4, 1, 21, 7, 12, 8]:
        ids = lab.entity_id[(lab.split == "test") & (lab.label == 1) & (lab.type == t)].values
        cand += list(rng.choice(ids, min(8, len(ids)), replace=False)) if len(ids) else []
    normals = lab.entity_id[(lab.split == "test") & (lab.label == 0)].values
    cand += list(rng.choice(normals, 400, replace=False))          # false alarms, if any, show up as Medium/High
    r = query.run_query(PROFILE, entities=list(cand), use_llm=False, limit=len(cand))
    rows = []
    for e in r["entities"]:
        lead = e["models"][e["lead_model"]]
        if lead["risk"] in ("High", "Medium"):
            rows.append((e["entity_id"], lead["risk"]))
    typ = lab.set_index("entity_id").type
    pick, per = [], {}
    for eid, risk in rows:                                        # at most 4 per shape, then fill
        t = typ.get(eid)
        k = "normal" if pd.isna(t) else int(t)
        if per.get(k, 0) < 4:
            pick.append(eid)
            per[k] = per.get(k, 0) + 1
    for eid, _ in rows:
        if len(pick) >= N:
            break
        if eid not in pick:
            pick.append(eid)
    return pick[:N], {str(k): v for k, v in per.items()}, typ


def main():
    t0 = time.time()
    override = _use_stamped_bundle_if_needed()
    ids, shapes, typ = pick_entities()
    base = query.run_query(PROFILE, entities=ids, use_llm=False, limit=len(ids))
    n0 = len(trace_lines())
    t1 = time.time()
    r1 = query.run_query(PROFILE, entities=ids, use_llm=True, limit=len(ids))
    wall1 = time.time() - t1
    new1 = [json.loads(x) for x in trace_lines()[n0:]]
    n1 = len(trace_lines())
    r2 = query.run_query(PROFILE, entities=ids, use_llm=True, limit=len(ids))
    new2 = [json.loads(x) for x in trace_lines()[n1:]]

    b = {e["entity_id"]: e for e in base["entities"]}
    rows = []
    for e in r1["entities"]:
        lead = e["models"][e["lead_model"]]
        ex = e.get("explanation", {})
        same = all(abs(e["models"][m]["probability"] - b[e["entity_id"]]["models"][m]["probability"]) < 1e-12
                   and e["models"][m]["risk"] == b[e["entity_id"]]["models"][m]["risk"] for m in e["models"])
        rows.append({"entity_id": e["entity_id"], "type": None if pd.isna(typ.get(e["entity_id"])) else int(typ.get(e["entity_id"])),
                     "lead_model": e["lead_model"], "risk": lead["risk"], "probability": lead["probability"],
                     "source": ex.get("source"), "verdict": ex.get("verdict"), "note": ex.get("note"),
                     "n_cited": len(ex.get("cited_event_ids") or []), "explanation": ex.get("explanation"),
                     "cited_event_ids": ex.get("cited_event_ids"), "model_output_unchanged": same})
    df = pd.DataFrame(rows)
    expl = [x for x in new1 if x.get("purpose") == "explanation"]
    lat = [x["latency_ms"] for x in expl if not x.get("cache_hit")]
    tok = [(x.get("prompt_tokens") or 0) + (x.get("completion_tokens") or 0) for x in expl if not x.get("cache_hit")]
    per_entity_calls = len(expl) / max(len(df), 1)
    n_llm = int((df.source == "llm").sum())
    res = {
        "dataset": "hdfs_v1", "bundle": r1["bundle"], "entities": int(len(df)), "shapes_picked": shapes,
        "risk_counts": df.risk.value_counts().to_dict(),
        "valid_json_rate": round(sum(1 for x in expl if x.get("ok")) / max(len(expl), 1), 3),
        "explained_by_llm": n_llm, "fallback_rate": round(float((df.source != "llm").mean()), 3),
        "fallback_notes": df.note.dropna().value_counts().to_dict(),
        "citation_retries": int(df.note.fillna("").str.contains("corrected on retry").sum()),
        "invalid_citation_rate_final": round(float(df.note.fillna("").str.contains("cited event ids not found").mean()), 3),
        "verdict_counts": df.verdict.value_counts(dropna=False).to_dict(),
        "verdict_agrees_with_model_flag": round(float((df.verdict == "anomalous").sum() / max(n_llm, 1)), 3),
        "model_output_unchanged_by_llm": bool(df.model_output_unchanged.all()),
        "llm_calls_first_run": len(expl), "calls_per_entity": round(per_entity_calls, 2),
        "latency_ms_median": float(np.median(lat)) if lat else None, "latency_ms_p95": float(np.quantile(lat, 0.95)) if lat else None,
        "tokens_per_call_median": float(np.median(tok)) if tok else None, "tokens_first_run_total": int(sum(tok)),
        "first_run_wall_s": round(wall1, 1),
        "second_run_calls": len([x for x in new2 if x.get("purpose") == "explanation"]),
        "second_run_cache_hit_rate": round(sum(1 for x in new2 if x.get("purpose") == "explanation" and x.get("cache_hit"))
                                           / max(len([x for x in new2 if x.get("purpose") == "explanation"]), 1), 3),
        "usage_summary_after": llm.usage_summary(), "total_wall_s": round(time.time() - t0, 1),
        "bundle_override": override,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "explanations_eval.json").write_text(json.dumps({"summary": res, "rows": rows}, indent=1, default=str))
    ex3 = df[df.source == "llm"].drop_duplicates("type").head(3)
    md = ["# LLM explanation evaluation (HDFS_v1, test period)", "",
          f"{len(df)} Medium/High entities, model `{llm._config().get('model', '')}` on Groq. The model's probability and risk are "
          f"never changed by the LLM (checked against a run with the LLM off: {res['model_output_unchanged_by_llm']}).", "",
          "| metric | value |", "|---|---|"]
    for k in ["valid_json_rate", "explained_by_llm", "fallback_rate", "citation_retries", "invalid_citation_rate_final",
              "verdict_agrees_with_model_flag", "latency_ms_median", "latency_ms_p95", "tokens_per_call_median",
              "calls_per_entity", "second_run_cache_hit_rate"]:
        md.append(f"| {k} | {res[k]} |")
    md += ["", "Verdict counts: " + json.dumps(res["verdict_counts"]), "", "## Three explanations, verbatim", ""]
    for _, x in ex3.iterrows():
        md += [f"**{x.entity_id}** (type {x.type}, model {x.lead_model}, risk {x.risk}, p={x.probability:.2f}; LLM verdict {x.verdict})", "",
               f"> {x.explanation}", "", f"cited: {', '.join(x.cited_event_ids or [])}", ""]
    (OUT / "explanations_eval.md").write_text("\n".join(md) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "usage_summary_after"}, indent=1, default=str))


if __name__ == "__main__":
    main()
