"""LLM-drafted profile for a new log source (build-order step 7).

The LLM writes the parsing rules ONCE; parsing itself stays deterministic regex (core.ingest).

  draft_profile(raw_path, dataset, label_file=None) ->
    1. sample ~200 lines (head + random byte offsets, so huge files stay cheap)
    2. ask the LLM for a draft: line regex, timestamp fields/format, grouping, extra masks, label source (or TODO).
       All log text and label-file text goes through llm.untrusted() under llm.SYSTEM_GUARD.
    3. validate deterministically on ~5,000 sampled lines (no LLM): parse rate, timestamp parse rate,
       plausibility and ordering, entity-key coverage, Drain3 dry run (templates, unique masked keys)
    4. if the parse rate or the timestamps fail, send failing lines back for ONE revision
    5. write the draft (status "draft - needs human approval") and a validation report

Nothing here names a source: every source-specific fact comes from the sample or the LLM's answer.
Timestamps without a year (syslog style) are supported in validation via line_format.timestamp.default_year;
core.ingest does not read that key yet, so such drafts are marked not onboardable until it does.
"""
from __future__ import annotations

import calendar
import collections
import json
import os
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from . import ingest, llm
from .templating import Templater

SAMPLE_HEAD = 80
SAMPLE_RANDOM = 120
VALIDATE_LINES = 5000
ORDER_BLOCK = 1000
MAX_CHARS = 300
LLM_LINES = 40          # lines actually sent to the LLM (provider per-request token limits); chosen for diversity
LLM_HEAD = 15
LLM_CHARS = 160
LLM_MAX_TOKENS = 1500
PASS_PARSE = 0.99
PASS_TS = 0.99
MIN_YEAR, MAX_YEAR_AHEAD = 1990, 1
STATUS = "draft - needs human approval"

STR_OR_NULL = {"type": ["string", "null"]}
DRAFT_SCHEMA = {
    "type": "object", "required": ["line_format", "grouping", "masks", "label_source", "notes"],
    "properties": {
        "line_format": {"type": "object", "required": ["regex", "timestamp", "body_field"], "properties": {
            "regex": {"type": "string", "minLength": 5},
            "timestamp": {"type": "object", "required": ["fields", "format"], "properties": {
                "fields": {"type": "array", "minItems": 1, "items": {"type": "string", "minLength": 1}},
                "format": {"type": "string", "minLength": 1},
                "default_year": {"type": ["integer", "null"]}}},
            "severity_field": STR_OR_NULL, "component_field": STR_OR_NULL,
            "body_field": {"type": "string", "minLength": 1}}},
        "grouping": {"type": "object", "required": ["mode", "entity_type", "key", "rationale"], "properties": {
            "mode": {"enum": ["session", "window"]}, "entity_type": {"type": "string", "minLength": 1},
            "key": {"type": "object", "required": ["source"], "properties": {
                "source": {"enum": ["body", "field"]}, "regex": STR_OR_NULL, "field": STR_OR_NULL}},
            "window_s": {"type": ["integer", "null"]}, "rationale": {"type": "string"}}},
        "masks": {"type": "array", "items": {"type": "object", "required": ["name", "regex"], "properties": {
            "name": {"type": "string", "minLength": 1}, "regex": {"type": "string", "minLength": 1}}}},
        "label_source": {"type": "object", "required": ["type"], "properties": {
            "type": {"enum": ["file", "line_field", "TODO"]}, "field": STR_OR_NULL,
            "negative_values": {"type": "array", "items": {"type": "string"}},
            "key_column": STR_OR_NULL, "label_column": STR_OR_NULL,
            "positive_values": {"type": "array", "items": {"type": "string"}}, "note": STR_OR_NULL}},
        "notes": {"type": "string"}}}

DIRECTORY_SCHEMA = {"type": "object", "additionalProperties": False,
                    "required": ["log_file", "context_files", "label_file"],
                    "properties": {"log_file": {"type": "string", "minLength": 1},
                                   "context_files": {"type": "array", "maxItems": 4,
                                                     "items": {"type": "string", "minLength": 1}},
                                   "label_file": {"type": ["string", "null"]}}}

INSTRUCTIONS = """You write the parsing profile for an unknown log format. Parsing will be done by deterministic code
using your rules, so be exact. Fill this JSON:

line_format.regex
  A Python `re` pattern anchored with ^ and $ that matches ONE whole log line, using named groups (?P<name>...).
  Group names: letters, digits, underscore. It MUST have a group for the free-text message (name it in body_field).
  Capture the severity/level and the component/logger/process as separate groups when they exist (else null).
  Make optional parts optional; allow variable whitespace (e.g. syslog pads single-digit days with two spaces).
  Fields may themselves contain brackets, colons or spaces: anchor on separators that are stable across ALL lines
  (e.g. "] - ", ": ", " - ") and use lazy groups like (?P<component>.*?) instead of character classes like [^\]]+.
line_format.timestamp
  fields: the group names whose values, joined with ONE space in that order, form the timestamp string.
  format: a Python strptime format for exactly that joined string, or "epoch" if it is unix seconds.
  Leave sub-second parts (e.g. ",547") out of the timestamp groups. If the lines contain no year, give a
  format without a year and set default_year to the most plausible year if the data shows one, else null.
grouping
  "session": most lines carry an identifier of one unit of work that starts and ends (a request, transaction,
  task, job, container or session id). key.source "field" with key.field = a captured group, or "body" with
  key.regex matching the id inside the message (NO capturing groups in key.regex; use (?:...)).
  "window": no such id; the entity is one value of a captured field (host, node, component, process) in a fixed
  time window: key.source "field", key.field, window_s (default 3600). Explain the choice in rationale.
  If a label file is supplied, the entity key MUST produce exactly the id values used in its key column.
masks
  Only for variable tokens WITHOUT digits that would otherwise split one event type into many (user names, host
  names). Paths, IPs, hex, UUIDs and any token containing a digit are already masked. Usually []. Non-capturing.
label_source
  "line_field" if a captured field marks each line normal/abnormal (give field and the values meaning normal in
  negative_values); "file" only if a label file sample is supplied and is a CSV with a header (give key_column,
  label_column, positive_values); otherwise "TODO" with a note: labels are a human decision.
Use supplied companion-file context to identify label files and entity identifiers, but never treat labels as features.
notes: anything a human reviewer should check."""

DIRECTORY_INSTRUCTIONS = ("You are choosing files for a log-profile drafting agent. From the supplied directory listing, "
    "choose exactly one raw log file to parse. Then choose up to four small text/CSV/README/metadata files that help "
    "identify the log format, entity keys, timestamps, or labels. Choose a label CSV only when its header/data clearly "
    "contains labels. Return paths exactly as listed. Do not choose binary files or treat companion files as log input.")


class DraftError(RuntimeError):
    pass


# ------------------------------------------------------------------ sampling
def _decode(b: bytes) -> str:
    return b.decode("utf-8", "replace").rstrip("\r\n")


def sample_lines(path, n_head=SAMPLE_HEAD, n_random=SAMPLE_RANDOM, seed=0) -> list[str]:
    """Head lines plus lines at random byte offsets (read the line after each offset)."""
    size = os.path.getsize(path)
    out = []
    with open(path, "rb") as f:
        for _ in range(n_head):
            b = f.readline()
            if not b:
                break
            out.append(_decode(b))
        rng = random.Random(seed)
        for off in sorted(rng.randrange(0, max(size, 1)) for _ in range(n_random)):
            f.seek(off)
            f.readline()
            b = f.readline()
            if b:
                out.append(_decode(b))
    return out


def contiguous_lines(path, n=ORDER_BLOCK, at=0.5) -> list[str]:
    """n consecutive lines starting near a relative position of the file (for the ordering check)."""
    size = os.path.getsize(path)
    out = []
    with open(path, "rb") as f:
        f.seek(int(size * at))
        if f.tell():
            f.readline()
        for _ in range(n):
            b = f.readline()
            if not b:
                break
            out.append(_decode(b))
    return out


# ------------------------------------------------------------------ deterministic validation
def to_profile(draft: dict, dataset: str) -> dict:
    """LLM answer -> a profile dict that core.ingest._compile accepts."""
    lf = dict(draft["line_format"])
    lf["timestamp"] = dict(lf["timestamp"])
    g = draft["grouping"]
    key = {"source": g["key"]["source"]}
    if key["source"] == "body":
        key["regex"] = g["key"].get("regex") or ""
    else:
        key["field"] = g["key"].get("field") or ""
    grouping = {"mode": g["mode"], "entity_type": g["entity_type"], "key": key}
    if g["mode"] == "window":
        grouping["window_s"] = int(g.get("window_s") or 3600)
    ls = {k: v for k, v in draft["label_source"].items() if v not in (None, [], "")}
    return {"dataset": dataset, "line_format": {
                "regex": lf["regex"], "timestamp": lf["timestamp"],
                "severity_field": lf.get("severity_field") or "severity",
                "component_field": lf.get("component_field") or "component", "body_field": lf["body_field"]},
            "grouping": grouping, "masks": [m for m in draft.get("masks", []) if _compiles(m.get("regex", ""))],
            "label_source": ls or {"type": "TODO"}}


def _compiles(rx: str) -> bool:
    try:
        re.compile(rx)
        return True
    except re.error:
        return False


def _ts_value(gd, spec, cache) -> int:
    """Like ingest._ts, plus default_year for formats without a year."""
    if spec.get("default_year") and spec["format"] != "epoch" and not re.search(r"%[Yy]", spec["format"]):
        raw = " ".join(gd.get(f, "") for f in spec["fields"])
        k = ("Y", raw)
        v = cache.get(k)
        if v is None:
            try:
                v = calendar.timegm(time.strptime(f"{int(spec['default_year'])} {raw}", "%Y " + spec["format"]))
            except (ValueError, TypeError):
                v = -1
            cache[k] = v
        return v
    try:
        return ingest._ts({f: gd.get(f, "") for f in spec["fields"]}, spec, cache)
    except Exception:
        return -1


def validate(prof: dict, lines: list[str], contig: list[str] | None = None, max_fail=30, max_ok=5) -> dict:
    """Deterministic checks of a profile on sample lines. Never calls an LLM."""
    rep = {"lines": len(lines), "errors": []}
    lf, g = prof["line_format"], prof["grouping"]
    try:
        c = ingest._compile({**prof, "masks": prof.get("masks", []), "label_source": {"type": "TODO"}})
    except (re.error, KeyError, TypeError) as e:
        rep["errors"].append(f"profile does not compile: {type(e).__name__}: {e}")
        rep.update(parse_rate=0.0, ts_rate=0.0, ts_plausible_rate=0.0, key_coverage=0.0, passed=False, failing=[])
        return rep
    groups = set(c["line"].groupindex)
    missing = [f for f in lf["timestamp"]["fields"] + [lf["body_field"]] if f not in groups]
    if g["key"]["source"] == "field" and g["key"].get("field") not in groups:
        missing.append(g["key"].get("field"))
    if missing:
        rep["errors"].append(f"groups referenced but not in regex: {missing}")
    spec = lf["timestamp"]
    now_year = datetime.now(timezone.utc).year
    lo = calendar.timegm((MIN_YEAR, 1, 1, 0, 0, 0))
    hi = calendar.timegm((now_year + MAX_YEAR_AHEAD, 12, 31, 23, 59, 59))
    cache, keys, failing, matched = {}, collections.Counter(), [], []
    n_parse = n_ts = n_plaus = n_key = 0
    ts_vals = []
    for line in lines:
        m = c["line"].match(line)
        if not m:
            if len(failing) < max_fail:
                failing.append({"reason": "regex_no_match", "line": line[:MAX_CHARS]})
            continue
        n_parse += 1
        if len(matched) < max_ok:
            matched.append(line[:MAX_CHARS])
        gd = m.groupdict(default="")
        ts = _ts_value(gd, spec, cache)          # -1 = could not parse; other negatives = parsed but pre-1970
        if ts != -1:
            n_ts += 1
            if lo <= ts <= hi:
                n_plaus += 1
                ts_vals.append(ts)
            elif len(failing) < max_fail:
                failing.append({"reason": "timestamp_implausible", "line": line[:MAX_CHARS]})
        if ts == -1 and len(failing) < max_fail:
            failing.append({"reason": "timestamp_unparsed", "line": line[:MAX_CHARS]})
        body = gd.get(c["body"], "") or ""
        ks = c["key_rx"].findall(body) if c["key_rx"] is not None else ([gd.get(c["key_field"], "")] if gd.get(c["key_field"], "") else [])
        if ks:
            n_key += 1
        k, _ = ingest.mask_message(body, c)
        keys[k] += 1
    n = max(len(lines), 1)
    rep["parse_rate"] = round(n_parse / n, 4)
    rep["ts_rate"] = round(n_ts / max(n_parse, 1), 4)
    rep["ts_plausible_rate"] = round(n_plaus / max(n_parse, 1), 4)
    rep["key_coverage"] = round(n_key / max(n_parse, 1), 4)
    if ts_vals:
        rep["ts_min"] = datetime.fromtimestamp(min(ts_vals), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        rep["ts_max"] = datetime.fromtimestamp(max(ts_vals), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        rep["_ts_sorted"] = sorted(ts_vals)
    if contig:
        seq = []
        for line in contig:
            m = c["line"].match(line)
            if m:
                t = _ts_value(m.groupdict(default=""), spec, cache)
                if t != -1:
                    seq.append(t)
        pairs = list(zip(seq, seq[1:]))
        rep["ordering_nondecreasing_rate"] = round(sum(b >= a for a, b in pairs) / len(pairs), 4) if pairs else None
    try:
        tp = Templater(sim_th=float(prof.get("drain_sim_th", 0.9))).fit(dict(keys))
        rep["drain_templates"] = len(tp.templates())
    except Exception as e:  # pragma: no cover
        rep["errors"].append(f"drain dry run failed: {e}")
        rep["drain_templates"] = None
    rep["unique_masked_keys"] = len(keys)
    rep["failing"] = failing
    rep["matched_examples"] = matched
    rep["passed"] = (not rep["errors"] and rep["parse_rate"] >= PASS_PARSE and rep["ts_rate"] >= PASS_TS
                     and rep["ts_plausible_rate"] >= PASS_TS)
    return rep


# ------------------------------------------------------------------ LLM steps
_GENERIC = None


def diverse_subset(lines, n=LLM_LINES, head=LLM_HEAD):
    """The first `head` lines for context, then one line per distinct generically-masked shape, up to n."""
    global _GENERIC
    if _GENERIC is None:
        import re as _re
        _GENERIC = {"mask": _re.compile("|".join(f"(?P<m{i}>{rx})" for i, (_, rx) in enumerate(ingest.GENERIC_MASKS))),
                    "mask_names": [nm for nm, _ in ingest.GENERIC_MASKS]}
    lines = [l for l in lines if l.strip()]
    out, seen = list(lines[:head]), set()
    for l in lines[head:]:
        shape = ingest.mask_message(l[:LLM_CHARS], _GENERIC)[0][:80]
        if shape not in seen:
            seen.add(shape)
            out.append(l)
        if len(out) >= n:
            break
    return out


def _messages(sample, label_sample=None, context_files=None):
    sub = diverse_subset(sample)
    user = "Sample lines from the log file (one per line):\n" + llm.untrusted("\n".join(l[:LLM_CHARS] for l in sub), "log_sample")
    if label_sample:
        user += "\n\nFirst lines of the label file supplied by the user:\n" + llm.untrusted("\n".join(label_sample), "label_file")
    if context_files:
        for name, content in context_files:
            user += f"\n\nSelected companion file {name}:\n" + llm.untrusted(content, "companion_file")
    return [{"role": "system", "content": llm.SYSTEM_GUARD + "\n\n" + INSTRUCTIONS}, {"role": "user", "content": user}]


def _revision_messages(sample, label_sample, draft, rep):
    msgs = _messages(sample[:LLM_LINES // 2], label_sample)
    stats = {k: rep.get(k) for k in ["parse_rate", "ts_rate", "ts_plausible_rate", "key_coverage", "errors"]}
    fails = "\n".join(f"{f['reason']}\t{f['line'][:LLM_CHARS]}" for f in rep.get("failing", [])[:15])
    msgs.append({"role": "assistant", "content": json.dumps(draft)})
    ok = "\n".join(l[:LLM_CHARS] for l in rep.get("matched_examples", [])[:5])
    msgs.append({"role": "user", "content": "Deterministic validation of that draft failed (need parse rate and timestamp "
                 f"rates >= {PASS_PARSE}). Stats: {json.dumps(stats)}\nLines your regex DID match:\n" + llm.untrusted(ok, "matched_lines") +
                 "\nFailing lines (reason TAB line); find what differs from the matched lines:\n" +
                 llm.untrusted(fails, "failing_lines") + "\nReturn a corrected full JSON draft. If some lines can never "
                 "match (e.g. continuation lines of multi-line stack traces), keep the regex for real log lines and say so in notes."})
    return msgs


def _default_split(rep):
    ts = rep.get("_ts_sorted") or []
    if len(ts) < 10:
        return {"train_end": "TODO", "valid_end": "TODO"}
    f = lambda q: datetime.fromtimestamp(ts[int(q * (len(ts) - 1))], tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    return {"train_end": f(0.6), "valid_end": f(0.8)}


def draft_profile(raw_path, dataset, label_file=None, out=None, report_dir=None, seed=0, log=print) -> dict:
    raw_path = Path(raw_path)
    if not llm.is_enabled():
        raise DraftError("drafting a profile needs the LLM (set LLM_PROVIDER and the key in .env)")
    context_files = []
    directory_root = None
    if raw_path.is_dir():
        from logpulse.agents.file_inspector import FileInspector
        directory_root = raw_path.resolve()
        inspector = FileInspector(raw_path)
        inventory = inspector.ls()
        readable = [f for f in inventory if f["readable_text"]]
        if not readable:
            raise DraftError(f"no readable log or context files found in {raw_path}")
        chooser_messages = [
            {"role": "system", "content": llm.SYSTEM_GUARD + "\n\n" + DIRECTORY_INSTRUCTIONS},
            {"role": "user", "content": "Choose files from this directory inventory.\n" +
             llm.untrusted(json.dumps(readable, ensure_ascii=False), "directory_inventory")},
        ]
        choice = llm.complete_json(chooser_messages, DIRECTORY_SCHEMA, purpose="profile_file_selection", max_tokens=700)
        allowed = {f["path"] for f in readable}
        log_file = choice["log_file"]
        selected_context = list(dict.fromkeys(choice["context_files"]))
        if log_file not in allowed or Path(log_file).suffix.lower() not in {".log", ".txt"}:
            raise DraftError("file-selection agent chose a log path that is not an available .log/.txt file")
        if any(p not in allowed for p in selected_context):
            raise DraftError("file-selection agent chose a context path outside the supplied directory listing")
        label_name = choice.get("label_file")
        if label_name is not None and label_name not in allowed:
            raise DraftError("file-selection agent chose a label path outside the supplied directory listing")
        if label_name and label_name not in selected_context:
            selected_context.append(label_name)
        for rel in selected_context:
            context_files.append((rel, inspector.read_sample(rel)))
        if label_file is None and label_name:
            label_file = raw_path / label_name
        log(f"directory agent selected log {log_file} and {len(selected_context)} context files")
        raw_path = raw_path / log_file
    sample = sample_lines(raw_path, seed=seed)
    val_lines = sample_lines(raw_path, n_head=0, n_random=VALIDATE_LINES, seed=seed + 1)
    contig = contiguous_lines(raw_path)
    label_sample = None
    if label_file and not context_files:
        with open(label_file, "r", errors="replace") as f:
            label_sample = [next(f, "").rstrip("\n") for _ in range(20)]
    calls = 0
    if context_files and label_file:
        label_rel = Path(label_file).resolve().relative_to(directory_root).as_posix() if directory_root else Path(label_file).name
        label_text = next((text for name, text in context_files if name == label_rel), None)
        if label_text is not None:
            label_sample = label_text.splitlines()[:20]
    draft = llm.complete_json(_messages(sample, label_sample, context_files), DRAFT_SCHEMA,
                              purpose="profile_draft", max_tokens=LLM_MAX_TOKENS)
    calls += 1
    prof = to_profile(draft, dataset)
    rep = validate(prof, val_lines, contig)
    revisions = 0
    if not rep["passed"]:
        log(f"draft failed validation (parse {rep['parse_rate']}, ts {rep['ts_rate']}); asking for one revision")
        draft2 = llm.complete_json(_revision_messages(sample, label_sample, draft, rep), DRAFT_SCHEMA,
                                   purpose="profile_draft_revision", max_tokens=LLM_MAX_TOKENS)
        calls += 1
        prof2 = to_profile(draft2, dataset)
        rep2 = validate(prof2, val_lines, contig)
        revisions = 1
        if (rep2["parse_rate"], rep2["ts_plausible_rate"]) >= (rep["parse_rate"], rep["ts_plausible_rate"]):
            draft, prof, rep = draft2, prof2, rep2
    root = Path(__file__).resolve().parents[2]
    def portable(p):
        p = Path(p).resolve()
        try:
            return str(p.relative_to(root))
        except ValueError:
            return str(p)
    if label_file and prof["label_source"].get("type") == "file":
        prof["label_source"]["path"] = portable(label_file)
    no_year = bool(prof["line_format"]["timestamp"].get("default_year")) and not re.search(r"%[Yy]", prof["line_format"]["timestamp"]["format"]) \
        and prof["line_format"]["timestamp"]["format"] != "epoch"
    horizons = [5, 60, 600] if prof["grouping"]["mode"] == "session" else [int(prof["grouping"].get("window_s", 3600)), 6 * int(prof["grouping"].get("window_s", 3600))]
    result = {"dataset": dataset, "status": STATUS, "description": f"LLM-drafted profile for {raw_path.name}",
              "default_raw_path": portable(raw_path), **{k: prof[k] for k in ["line_format", "grouping", "masks", "label_source"]},
              "split": _default_split(rep), "horizons_s": horizons, "lead_margin_s": 300,
              "draft_meta": {"model": os.environ.get("LLM_MODEL") or llm._config().get("model"), "llm_calls": calls,
                             "revisions": revisions, "grouping_rationale": draft["grouping"].get("rationale", ""),
                             "llm_notes": draft.get("notes", ""), "needs_ingest_default_year": no_year,
                             "onboardable_with_current_ingest": bool(rep["passed"] and not no_year and prof["label_source"].get("type") in ("file", "line_field")),
                             "review_checklist": ["check the regex on rejected lines", "confirm grouping key and window",
                                                  "confirm or supply the label source", "set split cut-offs and horizons",
                                                  "remove the status field once approved"]}}
    rep_out = {k: v for k, v in rep.items() if not k.startswith("_")}
    rep_out.update({"dataset": dataset, "raw_path": portable(raw_path), "llm_calls": calls, "revisions": revisions,
                    "selected_context_files": [name for name, _ in context_files],
                    "validated_on": f"{len(val_lines)} random lines + {len(contig)} contiguous lines"})
    out = Path(out) if out else Path("profiles/drafts") / f"{dataset}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    rd = Path(report_dir) if report_dir else Path("reports/profile_drafts")
    rd.mkdir(parents=True, exist_ok=True)
    (rd / f"{dataset}_validation.json").write_text(json.dumps(rep_out, indent=2))
    log(f"draft written to {out}; parse {rep['parse_rate']}, timestamps {rep['ts_rate']}/{rep['ts_plausible_rate']}, "
        f"key coverage {rep['key_coverage']}, templates {rep.get('drain_templates')}, revisions {revisions}")
    return {"profile": result, "validation": rep_out, "path": str(out)}
