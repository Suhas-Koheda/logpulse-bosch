"""Prediction agent: query a frozen bundle, score entities and attach evidence without training."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from logpulse.agents.day2 import CorrelationAgent, RecommendationAgent

from . import drift, explain, llm, paths, storage
from . import profile as P
from . import train as T
from .onboard import find_bundle
from .paths import canonical_dir


class BundleMissing(RuntimeError):
    pass


def _resolve_raw(prof, raw_path):
    r = raw_path or prof.get("default_raw_path")
    if r is None:
        raise BundleMissing("no raw path given and the profile has no default_raw_path")
    p = Path(r)
    if not p.is_absolute() and not p.exists():
        p = paths.ROOT / p
    return p


def load_bundle(profile_path, raw_path=None) -> dict:
    prof = P.load(profile_path)
    ds = prof["dataset"]
    raw = _resolve_raw(prof, raw_path)
    bdir, fp, _ = find_bundle(ds, raw, prof)
    if bdir is None:
        raise BundleMissing(
            f"onboarding required: no bundle for dataset '{ds}' with fingerprint {fp} "
            f"(run: logpulse onboard {raw} --profile {profile_path})"
        )
    stamp = canonical_dir(ds) / "fingerprint.json"
    if not stamp.exists() or json.loads(stamp.read_text()).get("fingerprint") != fp:
        raise BundleMissing(f"onboarding required: contract tables for '{ds}' do not match fingerprint {fp}")
    man = json.loads((bdir / "manifest.json").read_text())
    templates = {t["template_id"]: t for t in json.loads((bdir / "templates.json").read_text())}
    return {
        "dir": bdir,
        "prof": prof,
        "dataset": ds,
        "fingerprint": fp,
        "manifest": man,
        "plan": man["plan"],
        "templates": templates,
        "_specs": {},
        "_models": {},
    }


def _spec(b, name):
    if name not in b["_specs"]:
        b["_specs"][name] = joblib.load(b["dir"] / "features" / f"{name}.pkl")
    return b["_specs"][name]


def _model(b, name):
    if name not in b["_models"]:
        d = b["dir"]
        b["_models"][name] = {
            "booster": lgb.Booster(model_file=str(d / "models" / f"{name}.lgb.txt")),
            "calibrator": joblib.load(d / "models" / f"{name}.calibrator.pkl"),
            "tree": joblib.load(d / "trees" / f"{name}.pkl"),
            "meta": json.loads((d / "models" / f"{name}.meta.json").read_text()),
        }
    return b["_models"][name]


def _feature_phrase(name, value, templates):
    if ":" in name:
        kind, tid = name.split(":", 1)
        text = (templates.get(tid, {}).get("text") or tid)[:70]
        if kind == "count":
            return f'{value:g}x "{text}"'
        if kind == "first_s":
            return f'"{text}" first seen at +{value - 1:g}s' if value > 0 else f'"{text}" not seen'
    labels = {
        "nn_missing": "events missing vs nearest normal sequence",
        "nn_extra": "extra events vs nearest normal sequence",
        "nn_distance": "events away from nearest normal sequence",
        "markov_unseen": "transitions never seen in normal entities",
        "markov_max": "max transition surprise",
        "markov_sum": "total transition surprise",
        "markov_end": "surprise of how it ended",
        "oor_n_templates": "templates with out-of-range counts",
        "oor_gap": "out-of-range gap",
        "oor_n_events": "out-of-range event total",
        "n_events": "events",
        "duration_s": "s duration",
        "max_gap_s": "s longest gap",
        "last_event_s": "s since start to last event",
    }
    return f"{value:g} {labels.get(name, name)}"


def _templated_reason(model_name, p, risk, top):
    ups = [f["phrase"] for f in top if f["contribution"] > 0][:3]
    downs = [f["phrase"] for f in top if f["contribution"] < 0][:2]
    s = f"{model_name}: probability {p:.2f} ({risk})."
    if ups:
        s += " Raised by " + "; ".join(ups) + "."
    if downs:
        s += " Lowered by " + "; ".join(downs) + "."
    return s


def _events_for(ds, entity_ids, now_ts=None):
    d = canonical_dir(ds)
    con = storage.connect()
    con.register("sel", pd.DataFrame({"entity_id": list(entity_ids)}))
    cond = "" if now_ts is None else f"WHERE ev.ts <= {int(now_ts)}"
    return con.execute(f"""SELECT ee.entity_id, ev.event_id, ev.seq, ev.ts, ev.template_id
        FROM {storage.scan(d / "event_entity.parquet")} ee JOIN sel USING (entity_id)
        JOIN {storage.scan(d / "events.parquet")} ev USING (event_id) {cond} ORDER BY ee.entity_id, ev.ts, ev.seq""").df()


def _normal_example(ds, sel, X, spec, ref, risk_arr, now_ts, cache):
    """A Low-risk entity from the same batch whose counts are closest to the nearest normal vector (comparison over
    the non-workload templates), returned as run-length-compressed events; None if the batch has no Low entity."""
    key = tuple(np.asarray(ref).astype(int).tolist())
    if key in cache:
        return cache[key]
    low = np.where(np.asarray(risk_arr) == "Low")[0]
    if len(low) == 0:
        cache[key] = None
        return None
    cols = [j for j, t in enumerate(spec.vocab) if t not in set(getattr(spec, "workload", []) or [])]
    C = X[low][:, : len(spec.vocab)].toarray()[:, cols]
    d = np.abs(C - np.asarray(ref)[cols]).sum(axis=1)
    j = int(low[int(np.argmin(d))])
    eid, st = sel.entity_id.iloc[j], int(sel.start_ts.iloc[j])
    rows = _events_for(ds, [eid], now_ts)[["event_id", "ts", "template_id"]].to_dict("records")
    cache[key] = {"entity_id": eid, "start_ts": st, "runs": explain.rle(rows), "distance": float(d.min())}
    return cache[key]


def run_query(
    profile_path,
    raw_path=None,
    entities=None,
    t_from=None,
    t_to=None,
    model=None,
    now=None,
    use_llm=True,
    limit=20,
    progress=None,
) -> dict:
    b = load_bundle(profile_path, raw_path)
    prof, ds = b["prof"], b["dataset"]
    ents = pd.read_parquet(canonical_dir(ds) / "entities.parquet")
    if entities:
        ids = [x.strip() for x in (entities.split(",") if isinstance(entities, str) else entities) if x.strip()]
        sel = ents[ents.entity_id.isin(ids)]
        missing = sorted(set(ids) - set(sel.entity_id))
    elif t_from or t_to:
        lo = P.to_epoch(t_from) if t_from else -(10**12)
        hi = P.to_epoch(t_to) if t_to else 10**12
        sel = ents[(ents.start_ts >= lo) & (ents.start_ts < hi)]
        missing = []
    else:
        raise ValueError("give --entities or --from/--to")
    sel = sel.sort_values(["start_ts", "entity_id"]).reset_index(drop=True)
    if progress:
        progress(f"selected {len(sel):,} entities; loading frozen bundle (no training)")
    now_ts = P.to_epoch(now) if now else None
    plan = [m for m in b["plan"] if model is None or m["name"] == model]
    if not plan:
        raise ValueError(f"unknown model {model}; available: {[m['name'] for m in b['plan']]}")
    out = {
        "dataset": ds,
        "fingerprint": b["fingerprint"],
        "bundle": str(b["dir"]),
        "entity_type": b["manifest"].get("entity_type"),
        "selected": len(sel),
        "missing_ids": missing,
        "now": now,
        "models": [m["name"] for m in plan],
        "trained_anything": False,
        "entities": [],
        "summary": {},
    }
    if sel.empty:
        out["drift"] = None
        return out
    feats = {}
    for m in plan:
        if m["spec"] not in feats:
            if progress:
                progress(f"building point-in-time features: {m['spec']}")
            spec = _spec(b, m["spec"])
            X, names, _info = spec.build(ds, sel[["entity_id", "start_ts"]], now_ts=now_ts)
            feats[m["spec"]] = (X, names, spec)
    probs, risks = {}, {}
    for m in plan:
        if progress:
            progress(f"scoring with model {m['name']}")
        mod = _model(b, m["name"])
        X = feats[m["spec"]][0]
        feature_indices = mod["meta"].get("feature_indices", list(range(X.shape[1])))
        p = mod["calibrator"].predict(mod["booster"].predict(X[:, feature_indices]))
        probs[m["name"]] = p
        risks[m["name"]] = T.risk_level(p, mod["meta"]["risk_thresholds"])
        out["summary"][m["name"]] = {
            "High": int((risks[m["name"]] == "High").sum()),
            "Medium": int((risks[m["name"]] == "Medium").sum()),
            "Low": int((risks[m["name"]] == "Low").sum()),
        }
    # detail for the `limit` highest-probability entities
    best = np.max(np.vstack([probs[m["name"]] for m in plan]), axis=0)
    order = np.argsort(-best, kind="stable")[: max(0, int(limit))]
    explain_ids = []
    details = []
    for i in order:
        row = sel.iloc[i]
        ent = {"entity_id": row.entity_id, "start_ts": int(row.start_ts), "split": row.split, "models": {}}
        for m in plan:
            mod = _model(b, m["name"])
            X, full_names, spec = feats[m["spec"]]
            feature_indices = mod["meta"].get("feature_indices", list(range(X.shape[1])))
            names = mod["meta"].get("feature_names", full_names)
            xi = X[i, feature_indices]
            contrib = mod["booster"].predict(xi, pred_contrib=True)
            contrib = np.asarray(contrib.toarray() if hasattr(contrib, "toarray") else contrib).ravel()[:-1]
            xv = np.asarray(xi.toarray()).ravel()
            top_idx = np.argsort(-np.abs(contrib), kind="stable")[:5]
            top = [
                {
                    "feature": names[j],
                    "value": float(xv[j]),
                    "contribution": round(float(contrib[j]), 4),
                    "phrase": _feature_phrase(names[j], float(xv[j]), b["templates"]),
                }
                for j in top_idx
                if contrib[j] != 0
            ]
            p, r = float(probs[m["name"]][i]), str(risks[m["name"]][i])
            ent["models"][m["name"]] = {
                "probability": round(p, 4),
                "risk": r,
                "top_features": top,
                "tree_branch": T.tree_branch(mod["tree"], xi, names),
                "reason": _templated_reason(m["name"], p, r, top),
            }
        # the model with the highest risk drives the explanation; ties go to the model that sees the most of the
        # entity (full trace > longest horizon), so a finished entity is explained from all its events
        rank = {"High": 2, "Medium": 1, "Low": 0}
        span = {m["name"]: (m["offset"] is None, m["offset"] or 0) for m in plan}
        lead = max(
            ent["models"],
            key=lambda k: (rank.get(ent["models"][k]["risk"], 0), span[k], ent["models"][k]["probability"]),
        )
        ent["lead_model"] = lead
        # When requested, explain every displayed prediction, including Low-risk rows.
        # `limit` bounds the detail set (and therefore the number of provider calls).
        if use_llm:
            explain_ids.append(row.entity_id)
        details.append(ent)
    # Keep LLM prompts bounded to displayed predictions; correlate them against nearby entities from the whole log.
    detail_ids = [e["entity_id"] for e in details]
    detail_event_rows = _events_for(ds, detail_ids, now_ts) if detail_ids else pd.DataFrame()
    if details:
        context_lo = min(e["start_ts"] for e in details) - 600
        context_hi = max(e["start_ts"] for e in details) + 600
        correlation_context = ents[(ents.start_ts >= context_lo) & (ents.start_ts <= context_hi)][
            ["entity_id", "start_ts"]
        ]
        context_ids = correlation_context.entity_id.tolist()
        correlation_rows = _events_for(ds, context_ids, now_ts) if context_ids else pd.DataFrame()
    else:
        correlation_context, correlation_rows = pd.DataFrame(columns=["entity_id", "start_ts"]), pd.DataFrame()
    # Prepare batch context before explanations: the LLM should reason over the prediction,
    # correlations, and drift together, while leaving the frozen model probabilities unchanged.
    wide = max(plan, key=lambda m: (m["offset"] is None, m["offset"] or 0))
    ref_path = b["dir"] / "drift_reference.json"
    ref = json.loads(ref_path.read_text()) if ref_path.exists() else None
    if progress:
        progress("checking batch drift")
    out["drift"] = drift.check(
        ds,
        sel,
        _spec(b, wide["spec"]).template_freq,
        prof["drift_thresholds"],
        now_ts,
        int(prof.get("drift_min_events", 500)),
        ref=ref,
    )
    correlations, group_for = CorrelationAgent().run(
        details, correlation_rows, context_entities=correlation_context.to_dict("records")
    )
    by_group = {g["group_id"]: g for g in correlations}
    for group in correlations:
        shared = ", ".join(group.get("shared_templates", [])[:3]) or "similar event patterns"
        group["reason"] = (
            f"{group['entity_count']} entities started within {group['time_window_s']} seconds and were linked "
            f"through pairwise matches on {shared}. This is a pattern association, not proof of one root cause."
        )
        group["reason_source"] = "correlation rules (LLM explanation not requested or unavailable)"
    for ent in details:
        ent["correlation_group"] = group_for.get(ent["entity_id"])
    if progress:
        progress(
            f"attaching evidence for {len(detail_ids)} predictions and nearby events from {len(correlation_context)} entities"
        )
    evs = detail_event_rows if (explain_ids and use_llm and llm.is_enabled()) else None
    tpl_x = explain.with_descriptions(ds, b["templates"]) if evs is not None else b["templates"]
    lead_risk = {}
    for m in plan:
        lead_risk[m["name"]] = risks[m["name"]]
    normal_cache = {}
    for ent in details:
        lead = ent["models"][ent["lead_model"]]
        if ent["entity_id"] not in explain_ids:
            branch = " → ".join(lead.get("tree_branch", [])) or "No decision-tree branch available."
            ent["explanation"] = {
                "source": "tree",
                "verdict": None,
                "explanation": branch,
                "cited_event_ids": [],
                "note": "LLM explanations are off; showing the decision-tree branch.",
            }
            if progress:
                progress(f"decision-tree explanation attached: {ent['entity_id']}")
            continue
        if evs is None:
            note = "LLM disabled" if not llm.is_enabled() else "LLM explanation unavailable"
            ent["explanation"] = {
                "source": "template",
                "verdict": None,
                "explanation": lead["reason"],
                "cited_event_ids": [],
                "note": note,
            }
            if progress:
                progress(f"template fallback attached: {ent['entity_id']}")
            continue
        mspec = next(m for m in plan if m["name"] == ent["lead_model"])
        X, _, spec = feats[mspec["spec"]]
        i = int(sel.index[sel.entity_id == ent["entity_id"]][0])
        nn, normal_example = None, None
        try:
            ref = spec.nearest_normal_vector(X[i, : len(spec.vocab)])
            if ref is not None:
                nn = {t: int(c) for t, c in zip(spec.vocab, ref, strict=False) if c}
                normal_example = _normal_example(
                    ds, sel, X, spec, ref, lead_risk[ent["lead_model"]], now_ts, normal_cache
                )
        except Exception:
            nn = None
        e_rows = evs[evs.entity_id == ent["entity_id"]][["event_id", "ts", "template_id"]].to_dict("records")
        ent["explanation"] = explain.explain_entity(
            {"entity_id": ent["entity_id"], "start_ts": ent["start_ts"], "entity_type": out["entity_type"]},
            e_rows,
            tpl_x,
            lead["top_features"],
            lead["tree_branch"],
            nn,
            {"model": ent["lead_model"], "probability": lead["probability"], "risk": lead["risk"]},
            lead["reason"],
            normal_example=normal_example,
            correlation_context=by_group.get(ent["correlation_group"]),
            drift_context=out["drift"],
            progress=progress,
        )
        rec_from_llm = ent["explanation"].get("recommendation")
        if rec_from_llm:
            ent["recommendation"] = rec_from_llm
        if progress:
            progress(f"explanation complete: {ent['entity_id']} ({ent['explanation']['source']})")
    out["entities"] = details
    for ent in details:
        gid = ent["correlation_group"]
        ent["recommendation"] = RecommendationAgent().run(
            ent, by_group.get(gid), out["drift"], ent["explanation"].get("recommendation")
        )
        if gid and ent["explanation"].get("correlation_reason"):
            by_group[gid]["reason"] = ent["explanation"]["correlation_reason"]
            by_group[gid]["reason_source"] = "LLM using event, prediction, and correlation context"
    out["correlations"] = correlations
    out["agents"] = {
        "prediction": {"status": "complete", "entities": len(sel)},
        "correlation": {
            "status": "complete",
            "groups": len(correlations),
            "scope": "displayed predictions plus related entities/events within ten minutes",
        },
        "recommendation": {"status": "complete", "entities": len(details)},
    }
    if progress:
        progress(f"correlation complete: {len(correlations)} incident group(s)")
        progress(f"recommendations complete: {len(details)} prediction(s)")
        progress("analysis complete")
    if llm.is_enabled():
        out["llm_usage"] = llm.usage_summary()
    return out


def print_result(r) -> str:
    L = [
        f"dataset {r['dataset']}  bundle {r['fingerprint']}  ({r['bundle']})",
        f"selected {r['selected']} {r.get('entity_type') or 'entities'}"
        + (f"; unknown ids: {r['missing_ids']}" if r.get("missing_ids") else "")
        + "  | trained anything: no",
    ]
    for mname, s in r.get("summary", {}).items():
        L.append(f"  model {mname:>8}: High {s['High']:>6,}  Medium {s['Medium']:>6,}  Low {s['Low']:>8,}")
    d = r.get("drift")
    if d:
        js = "n/a (batch too small)" if d["js_divergence"] is None else f"{d['js_divergence']:.3f}"
        L.append(
            f"drift: {d['events']:,} events, unseen-template share {d['unseen_share']:.3f}, JS divergence {js}"
            + (f"  -> {d['message']}: {'; '.join(d['reasons'])}" if d["re_onboarding_recommended"] else "  -> ok")
        )
    L.append("")
    for e in r.get("entities", []):
        lead = e["models"][e["lead_model"]]
        L.append(
            f"{e['entity_id']}  start {pd.to_datetime(e['start_ts'], unit='s')}  [{e['split']}]  "
            + "  ".join(f"{k}={v['probability']:.2f}/{v['risk']}" for k, v in e["models"].items())
        )
        ex = e.get("explanation", {})
        if ex.get("source") == "llm":
            L.append(
                f"    LLM explanation (verdict {ex['verdict']}; model risk {lead['risk']} unchanged): {ex['explanation']}"
            )
            L.append(f"    cites: {', '.join(ex['cited_event_ids'])}")
        elif lead["risk"] != "Low":
            L.append(f"    reason: {lead['reason']}" + (f"  ({ex['note']})" if ex.get("note") else ""))
            L.append(f"    tree: {' AND '.join(lead['tree_branch'][:-1])}")
    return "\n".join(L)
