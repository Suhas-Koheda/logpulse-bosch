"""Evidence grounded explanations for displayed predictions. The model decides; the LLM only explains, and never overrides it.

Prompt contents (all log-derived text inside llm.untrusted()):
  * the entity's event sequence, run-length compressed, with event ids and time from entity start
  * descriptions of only the templates involved (bundle templates.json; falls back to the description cache
    data/canonical/<dataset>/template_descriptions.json; then to the template text)
  * the model's top features and the depth-3 tree branch
  * the nearest normal sequence for contrast (a real low-risk entity with the nearest normal shape when available,
    otherwise the nearest normal template counts) and the precomputed missing / extra templates against it
Every cited event id must exist in the entity's events (one corrective retry). Any failure (LLM off, invalid output
twice, bad citations after the retry) falls back to the templated reason. The output never carries a probability or
a risk level: those always come from the model.
"""

from __future__ import annotations

import json

from . import llm

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "verdict",
        "explanation",
        "cited_event_ids",
        "correlation_reason",
        "recommended_action",
        "recommendation_reason",
        "recommendation_confidence",
        "expected_impact",
    ],
    "properties": {
        "verdict": {"type": "string", "enum": ["anomalous", "normal", "uncertain"]},
        "explanation": {"type": "string", "minLength": 10},
        "cited_event_ids": {"type": "array", "items": {"type": "string"}},
        "correlation_reason": {"type": "string", "minLength": 8},
        "recommended_action": {"type": "string", "minLength": 8},
        "recommendation_reason": {"type": "string", "minLength": 8},
        "recommendation_confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "expected_impact": {"type": "string", "minLength": 8},
    },
}

INSTRUCTIONS = (
    "You explain to an on-call operator how a monitoring model assessed one log entity (a group of related log events). "
    "The model's probability and risk level are final: never restate them as your own judgement and never change them. "
    "The entity may have High, Medium, or Low risk; explain the evidence proportionally and do not call a low-risk entity anomalous.\n"
    "Write 2-3 short sentences for a non-technical reader. Use familiar words and explain unavoidable terms in ordinary "
    "words. Describe what the log says happened, then what expected steps were missing or "
    "extra and why that matters. State plainly when the evidence is weak. Do not mention template IDs, feature names, model "
    "names, decision trees, probabilities, risk labels, or words like 'anomalous'; explain the actual event in ordinary words. "
    "Do not invent causes. Also explain the correlation evidence and provide a cautious next-step recommendation using the context. "
    "Correlation is an association, not proof of a shared root cause. Recommendation confidence describes evidence strength, "
    "not the model probability. Never suggest destructive action. Cite 1-5 event ids that "
    "show the key events; copy ids exactly as they appear in the EVENT SEQUENCE. verdict = your reading: 'anomalous', 'normal' or "
    "'uncertain'."
)


def rle(events) -> list[dict]:
    """events: list of dicts with event_id, ts, template_id, in order -> runs of the same template."""
    runs = []
    for e in events:
        if runs and runs[-1]["template_id"] == e["template_id"]:
            r = runs[-1]
            r["count"] += 1
            r["last_event_id"], r["last_ts"] = e["event_id"], e["ts"]
        else:
            runs.append(
                {
                    "template_id": e["template_id"],
                    "count": 1,
                    "first_event_id": e["event_id"],
                    "last_event_id": e["event_id"],
                    "first_ts": e["ts"],
                    "last_ts": e["ts"],
                }
            )
    return runs


def _seq_text(runs, start_ts, max_runs=60, with_ids=True):
    lines = []
    for r in runs[:max_runs]:
        t0, t1 = r["first_ts"] - start_ts, r["last_ts"] - start_ts
        span = f"+{t0}s" if r["count"] == 1 else f"+{t0}s..+{t1}s"
        line = f"{span}\t{r['template_id']} x{r['count']}"
        if with_ids:
            ids = r["first_event_id"] if r["count"] == 1 else f"{r['first_event_id']} .. {r['last_event_id']}"
            line += f"\t[{ids}]"
        lines.append(line)
    if len(runs) > max_runs:
        lines.append(f"... {len(runs) - max_runs} more runs")
    return "\n".join(lines)


# ------------------------------------------------------------------ descriptions
def with_descriptions(dataset: str, templates: dict) -> dict:
    """Copy of {template_id: template} where empty descriptions are filled from the description cache
    (only when the cached text matches the template text). The bundle itself is never modified."""
    from .describe import load_cached

    cache = load_cached(dataset)
    out = {}
    for tid, t in templates.items():
        t = dict(t)
        c = cache.get(tid)
        if not t.get("description") and c and c.get("text") == t.get("text") and c.get("description"):
            t["description"] = c["description"]
            t["description_source"] = "cache"
        out[tid] = t
    return out


def _desc(templates, tid):
    t = templates.get(tid, {})
    if t.get("description"):
        return t["description"]
    if tid == "__unseen__":
        return "a message that matched no template seen during onboarding"
    return f'(no description) template text: "{t.get("text") or tid}"'


def diff_vs_normal(entity_counts: dict, nearest_normal: dict | None) -> tuple[list, list]:
    """Templates missing (normal has more) and extra (entity has more) against the nearest normal counts."""
    if not nearest_normal:
        return [], []
    missing, extra = [], []
    for t in sorted(set(entity_counts) | set(nearest_normal)):
        got, exp = int(entity_counts.get(t, 0)), int(nearest_normal.get(t, 0))
        if got < exp:
            missing.append({"template_id": t, "expected": exp, "got": got})
        elif got > exp:
            extra.append({"template_id": t, "expected": exp, "got": got})
    return missing, extra


def build_messages(
    entity,
    runs,
    templates,
    top_features,
    tree_branch,
    nearest_normal,
    model_info,
    normal_example=None,
    correlation_context=None,
    drift_context=None,
    return_context=False,
):
    counts = {}
    for r in runs:
        counts[r["template_id"]] = counts.get(r["template_id"], 0) + r["count"]
    missing, extra = diff_vs_normal(counts, nearest_normal)
    involved = sorted(
        {r["template_id"] for r in runs}
        | set(nearest_normal or {})
        | {r["template_id"] for r in (normal_example or {}).get("runs", [])}
    )
    tdesc = "\n".join(f"{t}: {_desc(templates, t)}" for t in involved)
    if normal_example and normal_example.get("runs"):
        normal = "a real low-risk entity with the nearest normal shape:\n" + _seq_text(
            normal_example["runs"], normal_example["start_ts"], with_ids=False
        )
    else:
        normal = (
            ("template counts: " + ", ".join(f"{t} x{c}" for t, c in (nearest_normal or {}).items()))
            if nearest_normal
            else "(no normal reference)"
        )

    def fmt(xs):
        return "; ".join(f"{x['template_id']} expected {x['expected']}, got {x['got']}" for x in xs) or "none"

    feats = (
        "\n".join(
            f"{f['feature']} = {f['value']:g} (pushes the score {'up' if f['contribution'] > 0 else 'down'}, "
            f"{f['contribution']:+.3f})"
            for f in top_features
        )
        or "(none)"
    )
    last = runs[-1]["last_ts"] - entity["start_ts"] if runs else 0
    data = (
        f"entity {entity['entity_id']} ({entity.get('entity_type', 'entity')}); {sum(counts.values())} events over "
        f"{last} s after it started\n"
        f"model {model_info['model']}: probability {model_info['probability']:.3f}, risk {model_info['risk']}\n\n"
        f"EVENT SEQUENCE (time from entity start, template, count, event ids):\n{_seq_text(runs, entity['start_ts'])}\n\n"
        f"NEAREST NORMAL SEQUENCE ({normal})\n\n"
        f"MISSING vs nearest normal: {fmt(missing)}\nEXTRA vs nearest normal: {fmt(extra)}\n\n"
        f"TEMPLATE DESCRIPTIONS (only the templates involved):\n{tdesc}\n\n"
        f"TOP MODEL FEATURES:\n{feats}\n\n"
        f"DECISION-TREE BRANCH:\n" + "\n".join(tree_branch or ["(none)"])
    )
    corr = "No correlation group was found for this entity."
    if correlation_context:
        corr_desc = "; ".join(
            f"{tid}: {_desc(templates, tid)}" for tid in correlation_context.get("shared_templates", [])
        )
        links = []
        for pair in correlation_context.get("pair_evidence", [])[:8]:
            pair_ids = " and ".join(pair.get("entities", []))
            pair_shared = ", ".join(pair.get("shared_templates", []))
            links.append(f"{pair_ids}: {pair.get('time_distance_s')}s apart; shared {pair_shared}")
        corr = (
            f"Incident group {correlation_context.get('group_id')}: {correlation_context.get('entity_count')} related entities "
            f"({correlation_context.get('predicted_count', 0)} scored predictions, {correlation_context.get('related_count', 0)} context entities), "
            f"within {correlation_context.get('time_window_s')} seconds; heuristic confidence {correlation_context.get('confidence')}; "
            f"shared templates: {corr_desc or ', '.join(correlation_context.get('shared_templates', []))}. "
            f"Example pairwise links: {'; '.join(links) or 'none recorded'}. "
            "This is pairwise pattern association and may connect entities transitively; do not claim every member shares every event."
        )
    drift = "Drift context unavailable."
    if drift_context:
        drift = (
            f"{drift_context.get('events')} events; unseen-template share {drift_context.get('unseen_share')}; "
            f"template-mix divergence {drift_context.get('js_divergence')}; "
            f"re-onboarding recommended {drift_context.get('re_onboarding_recommended')}; "
            f"reasons: {'; '.join(drift_context.get('reasons', [])) or 'none'}."
        )
    tool_data = {"evidence": data, "correlation": corr, "drift": drift}
    system = (
        llm.SYSTEM_GUARD + "\n\n" + INSTRUCTIONS + "\n\n"
        "You are a tool-using incident advisor. Before answering, call inspect_prediction and inspect_event_sequence. "
        "Also call inspect_correlations and inspect_drift before writing the correlation reason or recommendation. "
        "After reviewing all four tool results, call submit_advisor_answer exactly once with the final answer fields. "
        "Do not write a free-form final response. The submission will be checked against this schema:\n"
        + json.dumps(SCHEMA, ensure_ascii=False)
    )
    msgs = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": f"Analyze entity {entity['entity_id']}. Use the registered evidence tools, then explain the prediction, any correlation, and a safe next step.",
        },
    ]
    return (msgs, tool_data) if return_context else msgs


def explain_entity(
    entity,
    events,
    templates,
    top_features,
    tree_branch,
    nearest_normal,
    model_info,
    fallback_reason,
    normal_example=None,
    correlation_context=None,
    drift_context=None,
    progress=None,
    max_tokens=3000,
) -> dict:
    """Returns {source: 'llm'|'template', verdict, explanation, cited_event_ids, note?}.
    Never returns a probability or risk: the caller keeps the model's."""
    fb = {"source": "template", "verdict": None, "explanation": fallback_reason, "cited_event_ids": []}
    if not llm.is_enabled():
        return {**fb, "note": "LLM disabled"}
    runs = rle(events)
    valid = {e["event_id"] for e in events}
    msgs, context_data = build_messages(
        entity,
        runs,
        templates,
        top_features,
        tree_branch,
        nearest_normal,
        model_info,
        normal_example,
        correlation_context,
        drift_context,
        return_context=True,
    )
    corr_for_tools = dict(correlation_context) if correlation_context else None
    if corr_for_tools is not None:
        corr_for_tools["template_descriptions"] = {
            tid: _desc(templates, tid) for tid in corr_for_tools.get("shared_templates", [])
        }
    for attempt in (1, 2):
        try:
            from logpulse.agents.graph import run_advisor_graph

            out = run_advisor_graph(
                messages=msgs,
                schema=SCHEMA,
                prediction={
                    "model": model_info,
                    "top_features": top_features,
                    "tree_branch": tree_branch,
                    "model_reason": fallback_reason,
                },
                events=context_data["evidence"],
                correlation=corr_for_tools,
                drift=drift_context,
                purpose="explanation",
                progress=progress,
            )
        except (llm.LLMUnavailable, llm.LLMInvalidOutput) as e:
            if progress:
                progress(f"LangGraph advisor unavailable; using safe fallback ({type(e).__name__})")
            return {**fb, "note": f"LLM fallback: {type(e).__name__}"}
        bad = [i for i in out["cited_event_ids"] if i not in valid]
        if not bad and out["cited_event_ids"]:
            res = {
                "source": "llm",
                "verdict": out["verdict"],
                "explanation": out["explanation"],
                "cited_event_ids": out["cited_event_ids"],
                "tools_used": out.get("tools_used", []),
                "tool_outputs": out.get("tool_outputs", []),
                "correlation_reason": out["correlation_reason"],
                "recommendation": {
                    "action": out["recommended_action"],
                    "confidence": out["recommendation_confidence"],
                    "confidence_basis": out["recommendation_reason"],
                    "expected_impact": out["expected_impact"],
                    "evidence": [],
                    "source": "LLM using model, correlation, and drift context",
                },
            }
            if attempt == 2:
                res["note"] = "citations corrected on retry"
            return res
        problem = (
            f"These cited ids do not exist in the entity's events: {bad[:10]}." if bad else "You cited no event ids."
        )
        msgs = [
            *msgs,
            {"role": "assistant", "content": json.dumps(out)},
            {
                "role": "user",
                "content": problem + " Cite 1-5 ids copied exactly from the EVENT SEQUENCE. Return the corrected JSON.",
            },
        ]
    return {**fb, "note": "LLM fallback: cited event ids not found after retry"}
