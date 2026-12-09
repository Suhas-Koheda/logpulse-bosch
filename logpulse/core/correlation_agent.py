"""Deterministic incident correlation for one prediction batch.

Correlates nearby entities only when they also share a relatively uncommon event
template. This keeps routine templates from turning every busy period into an incident.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict


def correlate(
    entities: list[dict], event_rows, context_entities=None, window_s: int = 600
) -> tuple[list[dict], dict[str, str]]:
    if not entities or event_rows is None or len(event_rows) == 0:
        return [], {}
    prediction_ids = [str(e["entity_id"]) for e in entities]
    meta = {str(e["entity_id"]): {"entity_id": str(e["entity_id"]), "start_ts": int(e["start_ts"])} for e in entities}
    for e in context_entities or []:
        meta[str(e["entity_id"])] = {"entity_id": str(e["entity_id"]), "start_ts": int(e["start_ts"])}
    ids = list(meta)
    by_id = {eid: set() for eid in ids}
    first_seen = defaultdict(dict)
    for row in event_rows.itertuples(index=False):
        if row.entity_id in by_id:
            eid, tid = str(row.entity_id), str(row.template_id)
            by_id[eid].add(tid)
            ts = int(getattr(row, "ts", meta[eid]["start_ts"]))
            first_seen[eid][tid] = min(ts, first_seen[eid].get(tid, ts))
    freq = Counter(t for ts in by_id.values() for t in ts)
    n = len(ids)
    weights = {t: math.log((n + 1) / (c + 1)) + 0.15 for t, c in freq.items()}
    start = {eid: item["start_ts"] for eid, item in meta.items()}
    neighbors = defaultdict(list)
    pair_evidence = {}
    seen_pairs = set()
    for left in prediction_ids:
        for right in ids:
            if left == right:
                continue
            pair = frozenset((left, right))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            delta = abs(start[left] - start[right])
            if delta > window_s:
                continue
            shared = by_id[left] & by_id[right]
            if not shared:
                continue
            union = by_id[left] | by_id[right]
            sim = sum(weights.get(t, 0.0) for t in shared) / max(1e-9, sum(weights.get(t, 0.0) for t in union))
            if sim < 0.08:
                continue
            temporal = 1.0 - delta / max(1, window_s)
            score = 0.55 * temporal + 0.45 * sim
            neighbors[left].append(right)
            neighbors[right].append(left)
            pair_evidence[frozenset((left, right))] = {
                "entities": [left, right],
                "time_distance_s": delta,
                "shared_templates": sorted(shared, key=lambda t: -weights.get(t, 0.0))[:5],
                "confidence": round(min(0.98, score), 3),
            }
    groups, entity_group = [], {}
    seen = set()
    for eid in ids:
        if eid in seen or not neighbors[eid]:
            continue
        stack, members = [eid], []
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            members.append(current)
            stack.extend(neighbors[current])
        if len(members) < 2:
            continue
        member_set = set(members)
        evidence = [v for k, v in pair_evidence.items() if k <= member_set]
        gid = f"incident-{len(groups) + 1:02d}"
        confidence = round(sum(x["confidence"] for x in evidence) / max(1, len(evidence)), 3)
        shared_counts = Counter(t for x in evidence for t in x["shared_templates"])
        predicted = [x for x in members if x in prediction_ids]
        related = [x for x in members if x not in prediction_ids]
        group = {
            "group_id": gid,
            "entity_ids": members,
            "entity_count": len(members),
            "predicted_entity_ids": predicted,
            "related_entity_ids": related,
            "predicted_count": len(predicted),
            "related_count": len(related),
            "confidence": confidence,
            "time_window_s": window_s,
            "shared_templates": [t for t, _ in shared_counts.most_common(8)],
            "pair_evidence": evidence,
        }
        # A bounded, explainable evidence graph for UI triage. These are
        # association signals; the graph must not imply causal proof.
        template_pairs = defaultdict(list)
        for pair in evidence:
            for tid in pair["shared_templates"]:
                template_pairs[tid].append(pair)
        ranked_signals = []
        for tid, pairs in template_pairs.items():
            supporting_ids = sorted({eid for pair in pairs for eid in pair["entities"]})
            ranked_signals.append(
                {
                    "template_id": tid,
                    "pair_support": len(pairs),
                    "entity_support": len(supporting_ids),
                    "mean_pair_confidence": round(sum(p["confidence"] for p in pairs) / len(pairs), 3),
                    "first_seen_ts": min(
                        (first_seen[eid][tid] for eid in supporting_ids if tid in first_seen[eid]), default=None
                    ),
                }
            )
        ranked_signals.sort(
            key=lambda x: (x["pair_support"], x["entity_support"], x["mean_pair_confidence"]), reverse=True
        )
        graph_entities = sorted(members, key=lambda x: (x not in prediction_ids, x))[:12]
        graph_templates = [x["template_id"] for x in ranked_signals[:8]]
        graph_edges = [
            p
            for p in sorted(evidence, key=lambda x: (-x["confidence"], x["time_distance_s"]))[:20]
            if all(eid in graph_entities for eid in p["entities"])
        ]
        group["evidence_graph"] = {
            "entity_nodes": graph_entities,
            "template_nodes": graph_templates,
            "pair_edges": graph_edges,
            "candidate_signals": ranked_signals[:8],
            "omitted_entities": max(0, len(members) - len(graph_entities)),
            "interpretation": "Shared event patterns and timing identify investigation leads; they do not establish a root cause.",
        }
        groups.append(group)
        entity_group.update(dict.fromkeys(members, gid))
    return groups, entity_group
