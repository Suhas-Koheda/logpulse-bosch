"""Plain-language template descriptions, written once per template by the LLM.

Two destinations:
  describe_templates(path)          fills templates.json of a bundle being onboarded (before it is frozen)
  describe_to_cache(dataset, tps)   writes data/canonical/<dataset>/template_descriptions.json, keyed by template id
                                    and text, so a frozen bundle with empty descriptions still gets them (no unfreezing)
Skipped (descriptions stay empty) when the LLM is unavailable; nothing is retrained either way.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import llm
from .paths import canonical_dir

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["descriptions"],
    "properties": {
        "descriptions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["template_id", "description"],
                "properties": {"template_id": {"type": "string"}, "description": {"type": "string", "minLength": 3}},
            },
        }
    },
}

INSTRUCTIONS = (
    "You document log message templates for operators who are new to this system. For each template, write ONE "
    "plain-language sentence (max 30 words) saying what event it records and whether it normally indicates "
    "routine activity or a problem. <NUM>, <IP>, <PATH>, <HEX>, <*> are placeholders for variable values. "
    "When a share of training events is given, use it: a template that makes up a large share of events during "
    "normal operation is usually routine even if its text says 'exception' or 'error'; a very rare template "
    "is more likely to mark a problem. "
    'Return JSON: {"descriptions": [{"template_id": ..., "description": ...}]} covering every template given.'
)


def _describe_batch(chunk, freq=None) -> dict:
    """chunk: [{template_id, text}] -> {template_id: description}. freq: optional {template_id: share of training
    events} (label-free context). Raises llm.LLMUnavailable / LLMInvalidOutput."""

    def line(t):
        f = (freq or {}).get(t["template_id"])
        return f"{t['template_id']}\t{t['text']}" + (
            f"\t(share of training events: {100 * f:.4g}%)" if f is not None else ""
        )

    data = "\n".join(line(t) for t in chunk)
    msgs = [
        {"role": "system", "content": llm.SYSTEM_GUARD + "\n\n" + INSTRUCTIONS},
        {"role": "user", "content": "Templates (one per line, id TAB text):\n" + llm.untrusted(data, "templates")},
    ]
    out = llm.complete_json(msgs, SCHEMA, purpose="template_descriptions", max_tokens=4096)
    return {d["template_id"]: d["description"].strip() for d in out["descriptions"] if d["description"].strip()}


def describe_templates(path, batch=25, log=print, freq=None) -> dict:
    if not llm.is_enabled():
        return {"described": 0, "note": "LLM disabled; descriptions left empty"}
    with Path(path).open() as stream:
        tps = json.load(stream)
    todo = [t for t in tps if not t.get("description")]
    done = 0
    for i in range(0, len(todo), batch):
        chunk = todo[i : i + batch]
        try:
            got = _describe_batch(chunk, freq)
        except (llm.LLMUnavailable, llm.LLMInvalidOutput) as e:
            log(f"template descriptions stopped: {type(e).__name__}")
            break
        for t in chunk:
            if got.get(t["template_id"]):
                t["description"] = got[t["template_id"]]
                done += 1
    with Path(path).open("w") as stream:
        stream.write(json.dumps(tps, indent=1))
    return {"described": done, "of": len(tps)}


# ------------------------------------------------------------------ cache for frozen bundles
def cache_path(dataset: str):
    return canonical_dir(dataset) / "template_descriptions.json"


def load_cached(dataset: str) -> dict:
    """{template_id: {"text", "description"}}; empty if no cache exists."""
    p = cache_path(dataset)
    try:
        return json.loads(p.read_text()) if p.exists() else {}
    except (OSError, ValueError):
        return {}


def describe_to_cache(dataset: str, templates, batch=25, log=print, freq=None, force=False) -> dict:
    """templates: list of {template_id, text} (e.g. a bundle's templates.json). Describes only templates whose
    cached entry is missing or whose text changed; writes the cache file. Never touches a bundle."""
    cache = load_cached(dataset)
    todo = [
        t
        for t in templates
        if force
        or not (
            cache.get(t["template_id"], {}).get("text") == t["text"]
            and cache.get(t["template_id"], {}).get("description")
        )
    ]
    if not todo:
        return {"described": 0, "cached": len(cache), "note": "all templates already described"}
    if not llm.is_enabled():
        return {"described": 0, "cached": len(cache), "note": "LLM disabled; cache unchanged"}
    done = 0
    for i in range(0, len(todo), batch):
        chunk = todo[i : i + batch]
        try:
            got = _describe_batch(chunk, freq)
        except (llm.LLMUnavailable, llm.LLMInvalidOutput) as e:
            log(f"template descriptions stopped: {type(e).__name__}")
            break
        for t in chunk:
            if got.get(t["template_id"]):
                cache[t["template_id"]] = {"text": t["text"], "description": got[t["template_id"]]}
                done += 1
    p = cache_path(dataset)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cache, indent=1, sort_keys=True))
    return {"described": done, "cached": len(cache), "path": str(p)}
