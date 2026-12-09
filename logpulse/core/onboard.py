"""Phase 1: onboarding, once per dataset. Input: a raw path and a profile. Output: a frozen bundle.

bundles/<dataset>/<fingerprint>/
  manifest.json          fingerprint parts, model plan, file hashes (frozen)
  profile.json, templates.json, templater.pkl
  features/<spec>.pkl    fitted feature statistics (vocabulary, caps, 99.9th pcts, Markov chain, normal references)
  features/<spec>.markov.parquet, feature_stats.json
  models/<model>.lgb.txt, models/<model>.calibrator.pkl, models/<model>.meta.json
  trees/<model>.pkl, trees/<model>.txt
  metrics.json           train + validation (+ three consecutive validation periods)
  metrics_test.json      written once, after the bundle is frozen
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd

from . import contract, drift, labels
from . import profile as P
from . import train as T
from .features import FeatureSpec
from .fingerprint import fingerprint
from .paths import bundles_root, canonical_dir
from .templating import UNSEEN


class OnboardingError(RuntimeError):
    pass


def _sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def vocab_breakdown(X, names, y, p, thr) -> dict:
    """Entities containing events whose template was never mined ("novel vocabulary") vs the rest.
    The model's learned features treat such events as neutral, so these entities are reported separately:
    the system cannot know what a never-seen message means, and the drift check asks for re-onboarding."""
    col = names.index(f"count:{UNSEEN}") if f"count:{UNSEEN}" in names else None
    if col is None:
        return {}
    nov = np.asarray(X[:, col].toarray()).ravel() > 0
    y = np.asarray(y).astype(int)
    return {
        "novel_vocabulary_entities": int(nov.sum()),
        "novel_vocabulary_share": round(float(nov.mean()), 4),
        "novel_vocabulary_positives": int(y[nov].sum()),
        "novel_vocabulary_flagged_by_model": int((p[nov] >= thr).sum()),
        "known_vocabulary": T.scores(y[~nov], p[~nov], thr) if (~nov).any() else {},
    }


def find_bundle(dataset, raw_path, prof):
    fp, parts = fingerprint(raw_path, prof)
    b = bundles_root(dataset) / fp
    return (b if (b / "manifest.json").exists() else None), fp, parts


def label_check(prof, ents, plan) -> pd.DataFrame:
    rows = []
    tr, va, te = (ents.split == "train").values, (ents.split == "validation").values, (ents.split == "test").values
    seen = set()
    for m in plan:
        key = m["target_horizon"]
        if key in seen:
            continue
        seen.add(key)
        t = labels.targets(prof, ents, key)
        ytr = labels.train_target(t[tr], prof["split_epoch"]["train_end"])
        rows.append(
            {
                "target": "within entity" if key is None else f"next {key} s (lead {prof['lead_margin_s']} s)",
                "train_known_by_cutoff": int(ytr.sum()),
                "validation": int(t.y[va].sum()),
                "test": int(t.y[te].sum()),
            }
        )
    return pd.DataFrame(rows)


def onboard(raw_path, profile_path, force=False, log=print) -> dict:
    t_start = time.time()
    prof = P.load(profile_path)
    ds = prof["dataset"]
    bundle, fp, parts = find_bundle(ds, raw_path, prof)
    if bundle is not None and not force:
        log(f"bundle exists for fingerprint {fp}: reusing {bundle} (nothing trained)")
        return {"status": "reused", "bundle": str(bundle), "fingerprint": fp}
    bdir = bundles_root(ds) / fp
    if bdir.exists():
        shutil.rmtree(bdir)
    for sub in ["features", "models", "trees"]:
        (bdir / sub).mkdir(parents=True, exist_ok=True)

    # 1. contract tables (rebuilt only if the fingerprint changed)
    cdir = canonical_dir(ds)
    stamp = cdir / "fingerprint.json"
    if force or not stamp.exists() or json.loads(stamp.read_text()).get("fingerprint") != fp:
        log("building contract tables")
        q = contract.build(raw_path, prof, log=log)
        stamp.write_text(json.dumps({"fingerprint": fp, **parts, "build": q}, indent=1))
    else:
        saved = json.loads(stamp.read_text()).get("build", {})
        n_read, parsed = int(saved.get("lines_read", 0)), int(saved.get("parsed", 0))
        parse_rate = parsed / max(1, n_read)
        min_parse_rate = float(prof.get("min_parse_rate", 0.99))
        if n_read and parse_rate < min_parse_rate:
            raise OnboardingError(
                f"cached contract parsed only {parsed:,}/{n_read:,} lines ({parse_rate:.1%}); "
                f"minimum is {min_parse_rate:.1%}. The raw file does not match this profile or is corrupted. "
                f"Replace the raw log and force re-onboard; inspect {cdir / 'rejects.tsv'} for examples."
            )
        log("contract tables up to date")
    # 2. labels and label check
    lab_info = labels.build_labels(prof)
    ents = pd.read_parquet(cdir / "entities.parquet")
    plan = T.model_plan(prof)
    chk = label_check(prof, ents, plan)
    log("label check (positive entities per split):\n" + chk.to_string(index=False))
    low = chk[["train_known_by_cutoff", "validation", "test"]].min(axis=1) < int(prof["min_positives"])
    if low.any():
        (bdir / "ONBOARDING_STOPPED.json").write_text(
            json.dumps(
                {
                    "reason": f"fewer than {prof['min_positives']} positives in a split",
                    "label_check": chk.to_dict("records"),
                },
                indent=1,
            )
        )
        raise OnboardingError(
            f"label check failed: fewer than {prof['min_positives']} positive entities in a split:\n{chk.to_string(index=False)}"
        )

    # 3. templates (+ LLM descriptions if available)
    shutil.copy(cdir / "templates.json", bdir / "templates.json")
    shutil.copy(cdir / "templater.pkl", bdir / "templater.pkl")
    try:
        from .describe import describe_templates

        dinfo = describe_templates(bdir / "templates.json", log=log)
    except Exception as e:  # the LLM is optional at onboarding
        dinfo = {"described": 0, "note": f"descriptions skipped: {type(e).__name__}"}
    (bdir / "profile.json").write_text(json.dumps({k: v for k, v in prof.items() if not k.startswith("_")}, indent=1))

    # 4. features (statistics from train entities; "normal" = not known anomalous by the train cut-off)
    tr = (ents.split == "train").values
    va = (ents.split == "validation").values
    te = (ents.split == "test").values
    t_full = labels.targets(prof, ents, None)
    normal_ids = ents.entity_id[tr & (labels.train_target(t_full, prof["split_epoch"]["train_end"]) == 0)]
    from logpulse.agents.day2 import EDAAgent

    eda_agent = EDAAgent()
    feats, specs, fstats, feature_selection = {}, {}, {}, {}
    for m in plan:
        if m["spec"] in specs:
            continue
        t0 = time.time()
        cut = prof["split_epoch"]["train_end"]
        spec = FeatureSpec.fit(
            ds,
            ents,
            ents.entity_id[tr],
            normal_ids,
            m["offset"],
            m["add_end"],
            max_vocab=int(prof["max_vocab"]),
            first_k=int(prof["first_occurrence_top_k"]),
            now_ts=cut,
        )
        # training rows see only what had happened by the training boundary (matches the known-by-cut-off labels);
        # validation and test rows are built without that cap
        X_tr, names, info_tr = spec.build(ds, ents[tr], now_ts=cut)
        X_rest, _, info = spec.build(ds, ents[~tr])
        if info_tr["max_event_ts_minus_as_of"] > 0 or (
            m["offset"] is not None and info["max_event_ts_minus_as_of"] > 0
        ):
            raise OnboardingError("point-in-time guard violated")  # cannot happen; checked anyway
        import scipy.sparse as sp

        order = np.r_[np.where(tr)[0], np.where(~tr)[0]]
        X = sp.vstack([X_tr, X_rest], format="csr")[np.argsort(order)]
        specs[m["spec"]], feats[m["spec"]] = spec, (X, names)
        # EDA sees only the training-split candidate feature matrix, never labels,
        # validation rows, or test rows. Its recommendations define model columns.
        log(f"EDA Agent: calling training_feature_recommendations on train-only features for {m['spec']}")
        selection = eda_agent.registry.invoke("training_feature_recommendations", X[tr], names)
        feature_selection[m["spec"]] = selection
        joblib.dump(spec, bdir / "features" / f"{m['spec']}.pkl")
        spec.markov.to_parquet(bdir / "features" / f"{m['spec']}.markov.parquet", index=False)
        fstats[m["spec"]] = {
            "offset_s": m["offset"],
            "n_features": len(names),
            "vocab_size": len(spec.vocab),
            "n_features_selected_by_eda": selection["selected_count"],
            "clipped_workload_templates": spec.caps,
            "gap_p999_s": spec.gap_p999,
            "n_events_p999": spec.n_events_p999,
            "normal_reference_vectors": len(spec.normal_ref),
            "markov_transitions": len(spec.markov),
            "template_freq_train": spec.template_freq,
        }
        log(
            f"EDA[{m['spec']}]: kept {selection['selected_count']}/{selection['candidate_count']} training-varying, low-redundancy features"
        )
        log(f"features[{m['spec']}]: {X.shape[1]} candidates for {X.shape[0]:,} entities in {time.time() - t0:.0f}s")
    (bdir / "feature_stats.json").write_text(json.dumps(fstats, indent=1))
    (bdir / "feature_selection.json").write_text(json.dumps(feature_selection, indent=1, default=float))
    # learned drift thresholds: template-mix variability of training-period windows, from the widest feature spec
    widest = max(plan, key=lambda m: float("inf") if m["offset"] is None else m["offset"])["spec"]
    t0 = time.time()
    dref = drift.reference(ds, prof["split_epoch"]["train_end"], specs[widest].template_freq)
    dref["spec"] = widest
    (bdir / "drift_reference.json").write_text(json.dumps(dref, indent=1))
    log(f"drift reference: {len(dref['rows'])} window sizes in {time.time() - t0:.0f}s")

    # 5. train, calibrate, tree, validation metrics
    metrics = {
        "dataset": ds,
        "fingerprint": fp,
        "label_info": lab_info,
        "label_check": chk.to_dict("records"),
        "template_descriptions": dinfo,
        "eda_feature_selection": {
            spec: {
                "candidate_count": report["candidate_count"],
                "selected_count": report["selected_count"],
                "selected_features": report["selected_features"],
                "constant_features_dropped": report["constant_features_dropped"],
                "high_correlation_pairs_dropped": report["high_correlation_pairs_dropped"],
            }
            for spec, report in feature_selection.items()
        },
        "models": {},
    }
    thr_risk = prof["risk_thresholds"]
    for m in plan:
        t0 = time.time()
        X, names = feats[m["spec"]]
        t = labels.targets(prof, ents, m["target_horizon"])
        y_tr = labels.train_target(t[tr], prof["split_epoch"]["train_end"])
        y_va = t.y.values[va].astype(int)
        selected_indices = feature_selection[m["spec"]]["selected_indices"]
        selected_names = [names[i] for i in selected_indices]
        X_model = X[:, selected_indices]
        mod = T.fit_model(X_model[tr], y_tr, X_model[va], y_va, selected_names)
        p_va = T.predict(mod, X_model[va])
        mod["booster"].save_model(str(bdir / "models" / f"{m['name']}.lgb.txt"), num_iteration=mod["best_iteration"])
        joblib.dump(mod["calibrator"], bdir / "models" / f"{m['name']}.calibrator.pkl")
        joblib.dump(mod["tree"], bdir / "trees" / f"{m['name']}.pkl")
        (bdir / "trees" / f"{m['name']}.txt").write_text(T.tree_text(mod["tree"], selected_names))
        meta = {
            **m,
            "threshold": mod["threshold"],
            "risk_thresholds": thr_risk,
            "best_iteration": mod["best_iteration"],
            "train_rows_used": mod["train_rows"],
            "train_positives_known_by_cutoff": mod["train_positives"],
            "feature_names": selected_names,
            "feature_indices": selected_indices,
            "feature_selection_source": "training-split EDA (variance/correlation; no labels)",
        }
        (bdir / "models" / f"{m['name']}.meta.json").write_text(json.dumps(meta, indent=1))
        metrics["models"][m["name"]] = {
            "meaning": m["meaning"],
            "threshold": mod["threshold"],
            "best_iteration": mod["best_iteration"],
            "train": {
                "entities": int(tr.sum()),
                "positives_known_by_cutoff": int(y_tr.sum()),
                "rows_used": mod["train_rows"],
            },
            "validation": T.scores(y_va, p_va, mod["threshold"]),
            "validation_periods": T.period_spread(
                y_va, p_va, mod["threshold"], ents.start_ts.values[va], int(prof["validation_periods"])
            ),
            "validation_risk_levels": pd.Series(T.risk_level(p_va, thr_risk)).value_counts().to_dict(),
            "validation_vocabulary": vocab_breakdown(X[va], names, y_va, p_va, mod["threshold"]),
            "features_selected": len(selected_names),
        }
        v = metrics["models"][m["name"]]["validation"]
        log(
            f"model {m['name']}: validation P {v['precision']:.3f} R {v['recall']:.3f} F1 {v['f1']:.3f} PR-AUC {v['pr_auc']:.3f} ({time.time() - t0:.0f}s)"
        )
    (bdir / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))

    # 6. freeze: manifest with file hashes. Nothing below may change the bundle.
    files = sorted(p for p in bdir.rglob("*") if p.is_file())
    manifest = {
        "dataset": ds,
        "fingerprint": fp,
        "fingerprint_parts": parts,
        "created_utc": datetime.now(UTC).isoformat(),
        "plan": plan,
        "entity_type": prof["grouping"]["entity_type"],
        "grouping_mode": prof["grouping"]["mode"],
        "files": {str(p.relative_to(bdir)): _sha(p) for p in files},
    }
    (bdir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    log(f"bundle frozen: {bdir}")

    # 7. test, scored once with the frozen artifacts
    test = score_test(bdir, prof, ents, feats, te, log=log)
    return {
        "status": "onboarded",
        "bundle": str(bdir),
        "fingerprint": fp,
        "seconds": round(time.time() - t_start),
        "test": test,
        "eda_feature_selection": metrics["eda_feature_selection"],
    }


def score_test(bdir, prof, ents, feats, te, log=print):
    out_path = bdir / "metrics_test.json"
    if out_path.exists():
        raise OnboardingError("test already scored for this bundle; test data is scored once")
    man = json.loads((bdir / "manifest.json").read_text())
    res = {"scored_utc": datetime.now(UTC).isoformat(), "models": {}}
    for m in man["plan"]:
        import lightgbm as lgb

        booster = lgb.Booster(model_file=str(bdir / "models" / f"{m['name']}.lgb.txt"))
        cal = joblib.load(bdir / "models" / f"{m['name']}.calibrator.pkl")
        meta = json.loads((bdir / "models" / f"{m['name']}.meta.json").read_text())
        X, names = feats[m["spec"]]
        indices = meta.get("feature_indices", list(range(X.shape[1])))
        p = cal.predict(booster.predict(X[te][:, indices]))
        y = labels.targets(prof, ents, m["target_horizon"]).y.values[te].astype(int)
        res["models"][m["name"]] = T.scores(y, p, meta["threshold"])
        res["models"][m["name"]]["vocabulary"] = vocab_breakdown(X[te], names, y, p, meta["threshold"])
        r = res["models"][m["name"]]
        kv = r["vocabulary"].get("known_vocabulary", {})
        log(
            f"TEST {m['name']}: P {r['precision']:.3f} R {r['recall']:.3f} F1 {r['f1']:.3f} PR-AUC {r['pr_auc']:.3f} | "
            f"known vocabulary F1 {kv.get('f1', float('nan')):.3f}; novel-vocabulary entities {r['vocabulary'].get('novel_vocabulary_entities', 0):,}"
        )
    out_path.write_text(json.dumps(res, indent=1, default=float))
    return res
