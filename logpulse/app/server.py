"""LogPulse demo app: a small local web server (standard library only) that runs the real pipeline.

  .venv/bin/python -m logpulse.app.server [--port 8050]     ->  http://127.0.0.1:8050/

API (JSON):
  GET  /api/datasets                         profiles, bundle status, model metrics, default inputs
  POST /api/query     {dataset, mode, from, to, entities, model, now, use_llm, limit}   -> core.query.run_query
  GET  /api/events?dataset=..&entity=..      log lines of one entity
  POST /api/parse     {dataset, lines}       -> parse + mask + template + entity for pasted raw lines
  POST /api/onboard   {dataset, force}       -> background job (core.onboard.onboard)
  POST /api/draft     {path, dataset}        -> background job (core.profile_draft.draft_profile)
  GET  /api/jobs/<id>                        job status + log
  GET  /api/metrics?dataset=..               bundle metrics, label check, feature stats, templates
"""
from __future__ import annotations

import argparse
import io
import json
import threading
import time
import traceback
import uuid
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"
PROFILES = ROOT / "profiles"
JOBS: dict = {}
LOCK = threading.Lock()


def _profiles():
    out = {}
    for p in sorted(PROFILES.glob("*.json")):
        try:
            d = json.loads(p.read_text())
            out[d["dataset"]] = p
        except Exception:
            continue
    return out


def _raw(prof):
    r = Path(prof["default_raw_path"])
    return r if r.is_absolute() else ROOT / r


def datasets():
    from logpulse.core import profile as P
    from logpulse.core.onboard import find_bundle
    res = []
    for name, path in _profiles().items():
        prof = P.load(path)
        item = {"dataset": name, "profile": str(path.relative_to(ROOT)), "description": prof.get("description", ""),
                "mode": prof["grouping"]["mode"], "entity_type": prof["grouping"]["entity_type"],
                "raw_path": prof.get("default_raw_path"), "split": prof["split"], "horizons_s": prof["horizons_s"],
                "bundle": None, "models": []}
        try:
            b, fp, parts = find_bundle(name, _raw(prof), prof)
            item["fingerprint"] = fp
            if b is not None:
                item["bundle"] = str(b.relative_to(ROOT))
                m = json.loads((b / "metrics.json").read_text())
                t = json.loads((b / "metrics_test.json").read_text()) if (b / "metrics_test.json").exists() else {"models": {}}
                for k, v in m["models"].items():
                    item["models"].append({"name": k, "meaning": v["meaning"], "val": v["validation"], "test": t["models"].get(k),
                                           "val_periods": v["validation_periods"]["spread"]})
        except Exception as e:
            item["error"] = f"{type(e).__name__}: {e}"
        ents = ROOT / "data" / "canonical" / name / "entities.parquet"
        if ents.exists():
            lo = duckdb.connect().execute(f"SELECT min(start_ts) FROM read_parquet('{ents}') WHERE split = 'test'").fetchall()[0][0]
            if lo is not None:
                step = 600 if prof["grouping"]["mode"] == "session" else 3 * 3600
                start = ((lo + 4 * 3600) // 3600) * 3600
                item["default_from"] = pd.to_datetime(start, unit="s").strftime("%Y-%m-%d %H:%M:%S")
                item["default_to"] = pd.to_datetime(start + step, unit="s").strftime("%Y-%m-%d %H:%M:%S")
        res.append(item)
    return res


def query(body):
    from logpulse.agents.day2 import PredictionAgent
    prof_path = _profiles()[body["dataset"]]
    def run(log):
        t0 = time.time()
        r = PredictionAgent().run(prof_path,
            entities=body.get("entities") if body.get("mode") == "entities" else None,
            t_from=body.get("from") if body.get("mode") != "entities" else None,
            t_to=body.get("to") if body.get("mode") != "entities" else None,
            model=body.get("model") or None, now=body.get("now") or None,
            use_llm=bool(body.get("use_llm")), limit=int(body.get("limit") or 15), progress=log)
        r["seconds"] = round(time.time() - t0, 1)
        return r
    return start_job("query", run)


def events(dataset, entity, limit=300):
    d = ROOT / "data" / "canonical" / dataset
    con = duckdb.connect()
    df = con.execute(f"""SELECT ev.event_id, ev.ts, ev.template_id, ev.severity_raw, ev.component, ev.body
        FROM read_parquet('{d / 'event_entity.parquet'}') ee JOIN read_parquet('{d / 'events.parquet'}') ev USING (event_id)
        WHERE ee.entity_id = ? ORDER BY ev.ts, ev.seq LIMIT {int(limit)}""", [entity]).df()
    df["time"] = pd.to_datetime(df.ts, unit="s").dt.strftime("%Y-%m-%d %H:%M:%S")
    tp = {t["template_id"]: t for t in json.loads((d / "templates.json").read_text())}
    try:
        from logpulse.core.describe import load_cached
        desc = load_cached(dataset)
    except Exception:
        desc = {}
    df["template_text"] = df.template_id.map(lambda t: tp.get(t, {}).get("text", "(unseen in training)"))
    df["description"] = df.template_id.map(lambda t: tp.get(t, {}).get("description") or desc.get(t, {}).get("description", ""))
    return df.drop(columns=["ts"]).to_dict("records")


def parse_lines(body):
    from logpulse.core import ingest, profile as P
    from logpulse.core.templating import Templater
    prof = P.load(_profiles()[body["dataset"]])
    c = ingest._compile(prof)
    d = ROOT / "data" / "canonical" / prof["dataset"]
    tp = Templater.load(d / "templater.pkl")
    texts = {t["template_id"]: t["text"] for t in json.loads((d / "templates.json").read_text())}
    out = []
    for line in [l for l in body.get("lines", "").splitlines() if l.strip()][:200]:
        row = {"line": line}
        m = c["line"].match(line)
        if not m:
            row["error"] = "line does not match the profile's regex (would go to rejects.tsv)"
            out.append(row)
            continue
        gd = m.groupdict(default="")
        ts = ingest._ts(gd, c["ts"], {})
        b = gd.get(c["body"], "") or ""
        key, params = ingest.mask_message(b, c)
        tid = tp.assign(key)
        if c["key_rx"] is not None:
            keys = list(dict.fromkeys(c["key_rx"].findall(b)))
        else:
            keys = [gd.get(c["key_field"], "")]
        g = prof["grouping"]
        ent = [f"{k}@{(ts // int(g['window_s'])) * int(g['window_s'])}" for k in keys] if g["mode"] == "window" else keys
        row.update({"fields": {k: v for k, v in gd.items() if k != c["body"]}, "timestamp": ts,
                    "time": pd.to_datetime(ts, unit="s").strftime("%Y-%m-%d %H:%M:%S") if ts >= 0 else "unparseable",
                    "body": b, "masked_key": key, "params": params, "template_id": tid, "template_text": texts.get(tid, "(no match: unseen)"),
                    "entities": ent, "label_field": c["label"], "label_value": gd.get(c["label"]) if c["label"] else None})
        out.append(row)
    return {"dataset": prof["dataset"], "mode": prof["grouping"]["mode"], "rows": out}


def sample_lines(dataset, n=8):
    from logpulse.core import profile as P
    prof = P.load(_profiles()[dataset])
    lines = []
    with open(_raw(prof), "rb") as f:
        for i, b in enumerate(f):
            if i >= n:
                break
            lines.append(b.decode("utf-8", "replace").rstrip("\n"))
    return lines


def browse_path(raw_path=""):
    p = Path(raw_path) if raw_path else ROOT
    p = p if p.is_absolute() else ROOT / p
    p = p.resolve()
    try:
        p.relative_to(ROOT.resolve())
    except ValueError:
        raise ValueError("browse paths must stay inside the project folder")
    if not p.exists():
        raise FileNotFoundError(f"path not found: {p}")
    if p.is_file():
        p = p.parent
    entries = []
    for child in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
        if child.name.startswith("."):
            continue
        if child.is_dir():
            entries.append({"name": child.name, "path": str(child.relative_to(ROOT)), "kind": "directory"})
        elif child.suffix.lower() in {".log", ".txt", ".csv"}:
            entries.append({"name": child.name, "path": str(child.relative_to(ROOT)), "kind": "file",
                            "bytes": child.stat().st_size})
    parent = str(p.parent.relative_to(ROOT)) if p != ROOT else None
    return {"current": str(p.relative_to(ROOT)), "parent": parent, "entries": entries}


def metrics(dataset):
    from logpulse.core import profile as P
    from logpulse.core.onboard import find_bundle
    prof = P.load(_profiles()[dataset])
    b, fp, parts = find_bundle(dataset, _raw(prof), prof)
    if b is None:
        return {"dataset": dataset, "bundle": None, "fingerprint": fp}
    m = json.loads((b / "metrics.json").read_text())
    fs = json.loads((b / "feature_stats.json").read_text()) if (b / "feature_stats.json").exists() else {}
    for v in fs.values():
        v.pop("template_freq_train", None)
    tps = json.loads((b / "templates.json").read_text())
    try:
        from logpulse.core.describe import load_cached
        desc = load_cached(dataset)
        for t in tps:
            if not t.get("description"):
                t["description"] = desc.get(t["template_id"], {}).get("description", "")
    except Exception:
        pass
    trees = {p.stem: p.read_text() for p in sorted((b / "trees").glob("*.txt"))}
    return {"dataset": dataset, "bundle": str(b.relative_to(ROOT)), "fingerprint": fp, "fingerprint_parts": parts,
            "label_check": m.get("label_check"), "label_info": m.get("label_info"), "feature_stats": fs,
            "templates": tps, "trees": trees,
            "drift_reference": json.loads((b / "drift_reference.json").read_text()) if (b / "drift_reference.json").exists() else None}


class _Log(io.StringIO):
    def __init__(self, job):
        super().__init__()
        self.job = job

    def write(self, s):
        _record_job_log(self.job, s)
        return len(s)


def _record_job_log(job, message):
    stamp = time.strftime("%H:%M:%S")
    for line in str(message).splitlines():
        if line.strip():
            job["log"].append(f"{stamp}  {line.rstrip()}")


def start_job(kind, fn):
    jid = uuid.uuid4().hex[:8]
    job = {"id": jid, "kind": kind, "status": "running", "log": [], "result": None, "started": time.time()}
    JOBS[jid] = job

    def run():
        try:
            with redirect_stdout(_Log(job)):
                job["result"] = fn(lambda s: _record_job_log(job, s))
            job["status"] = "done"
        except Exception as e:
            job["status"] = "error"
            _record_job_log(job, f"{type(e).__name__}: {e}")
            _record_job_log(job, traceback.format_exc(limit=3))
        job["seconds"] = round(time.time() - job["started"], 1)

    threading.Thread(target=run, daemon=True).start()
    return job


def onboard_job(body):
    from logpulse.agents.day2 import ModelTrainingAgent
    from logpulse.core import profile as P
    path = _profiles()[body["dataset"]]
    prof = P.load(path)
    return start_job("onboard", lambda log: ModelTrainingAgent().run(
        _raw(prof), path, force=bool(body.get("force")), log=log))


def eda_summary(dataset):
    from logpulse.agents.day2 import EDAAgent
    if dataset not in _profiles():
        raise KeyError(f"unknown dataset profile: {dataset}")
    return EDAAgent().run(dataset)


def draft_job(body):
    from logpulse.core.profile_draft import draft_profile
    p = Path(body["path"])
    p = p if p.is_absolute() else ROOT / p
    if not p.exists() or not (p.is_file() or p.is_dir()):
        raise FileNotFoundError(f"file or dataset directory not found: {p}")
    return start_job("draft", lambda log: draft_profile(p, body["dataset"], label_file=body.get("label_file") or None))


def approve_profile(dataset):
    import re
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", dataset):
        raise ValueError("dataset name must contain only letters, numbers, underscore, or hyphen")
    draft = (PROFILES / "drafts" / f"{dataset}.json").resolve()
    draft.relative_to((PROFILES / "drafts").resolve())
    if not draft.is_file():
        raise FileNotFoundError(f"profile draft not found: {dataset}")
    prof = json.loads(draft.read_text())
    meta = prof.get("draft_meta", {})
    if not meta.get("onboardable_with_current_ingest"):
        raise ValueError("this draft is not ready for onboarding; add/fix its labels, timestamp format, or grouping first")
    labels = prof.get("label_source", {})
    if labels.get("type") == "file":
        lp = Path(labels.get("path", ""))
        lp = lp if lp.is_absolute() else ROOT / lp
        if not lp.is_file():
            raise FileNotFoundError(f"label file referenced by draft is missing: {lp}")
    target = PROFILES / f"{dataset}.json"
    if target.exists():
        raise FileExistsError(f"profile already exists: {target.relative_to(ROOT)}")
    prof["status"] = "approved by user"
    target.write_text(json.dumps(prof, indent=2))
    from logpulse.core import profile as P
    P.load(target)
    return {"dataset": dataset, "profile": str(target.relative_to(ROOT)),
            "next_step": "Select this dataset in Onboard / bundle to train its prediction model."}


DRAFT_SOURCES = ["data/raw/HDFS_v1/HDFS.log", "data/raw/BGL/BGL.log", "data/raw/Zookeeper/Zookeeper.log", "data/raw/OpenSSH/SSH.log", "data/raw/Linux/Linux.log",
                 "data/raw/Apache/Apache.log", "data/raw/HealthApp/HealthApp.log", "data/raw/Proxifier/Proxifier.log",
                 "data/raw/HPC/HPC.log", "data/raw/Mac/Mac.log"]


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj, ctype="application/json"):
        data = obj if isinstance(obj, (bytes, bytearray)) else json.dumps(obj, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _err(self, e):
        self._send(400, {"error": f"{type(e).__name__}: {e}"})

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/day1":
                return self._send(200, (ROOT / "reports/dashboard/index.html").read_bytes(), "text/html; charset=utf-8")
            if u.path.endswith(".html") and "/" not in u.path.strip("/"):
                f = ROOT / "reports" / "dashboard" / u.path.strip("/")
                if f.exists():
                    return self._send(200, f.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/datasets":
                return self._send(200, {"datasets": datasets(), "draft_sources": [s for s in DRAFT_SOURCES if (ROOT / s).exists()]})
            if u.path == "/api/events":
                return self._send(200, {"events": events(q["dataset"], q["entity"], int(q.get("limit", 100)))})
            if u.path == "/api/sample":
                return self._send(200, {"lines": sample_lines(q["dataset"], int(q.get("n", 8)))})
            if u.path == "/api/browse":
                return self._send(200, browse_path(q.get("path", "")))
            if u.path == "/api/metrics":
                return self._send(200, metrics(q["dataset"]))
            if u.path == "/api/eda":
                return self._send(200, eda_summary(q["dataset"]))
            if u.path.startswith("/api/jobs/"):
                j = JOBS.get(u.path.rsplit("/", 1)[-1])
                return self._send(200 if j else 404, j or {"error": "no such job"})
            self._send(404, {"error": "not found"})
        except Exception as e:
            self._err(e)

    def do_POST(self):
        u = urlparse(self.path)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if u.path == "/api/query":
                return self._send(200, query(body))
            if u.path == "/api/parse":
                return self._send(200, parse_lines(body))
            if u.path == "/api/onboard":
                return self._send(200, onboard_job(body))
            if u.path == "/api/draft":
                return self._send(200, draft_job(body))
            if u.path == "/api/approve-profile":
                return self._send(200, approve_profile(body["dataset"]))
            self._send(404, {"error": "not found"})
        except Exception as e:
            self._err(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8050)
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"LogPulse app on http://127.0.0.1:{a.port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
