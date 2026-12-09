"""Local web console for the profile-driven Day 2 workflow.

The server exposes only onboarding, frozen-bundle prediction, evidence,
profile drafting, EDA, and job inspection.  No legacy Day 1 routes are kept.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import threading
import time
import traceback
import uuid
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

from logpulse.core import storage

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"
PROFILES = ROOT / "profiles"
JOBS: dict[str, dict] = {}
LOCK = threading.Lock()
EDA_LOCKS: dict[str, threading.Lock] = {}
EDA_CACHE_VERSION = 2


def _profiles() -> dict[str, Path]:
    out: dict[str, Path] = {}
    for path in sorted(PROFILES.glob("*.json")):
        try:
            profile = json.loads(path.read_text())
            out[profile["dataset"]] = path
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"skipping invalid profile {path}: {type(exc).__name__}", flush=True)
    return out


def _raw(profile: dict) -> Path:
    raw_path = Path(profile["default_raw_path"])
    return raw_path if raw_path.is_absolute() else ROOT / raw_path


def datasets() -> list[dict]:
    from logpulse.core import profile as profile_module
    from logpulse.core.onboard import find_bundle

    results = []
    for name, path in _profiles().items():
        prof = profile_module.load(path)
        item: dict = {
            "dataset": name,
            "profile": str(path.relative_to(ROOT)),
            "description": prof.get("description", ""),
            "mode": prof["grouping"]["mode"],
            "entity_type": prof["grouping"]["entity_type"],
            "raw_path": prof.get("default_raw_path"),
            "split": prof["split"],
            "horizons_s": prof["horizons_s"],
            "bundle": None,
            "models": [],
        }
        try:
            bundle, fingerprint, _parts = find_bundle(name, _raw(prof), prof)
            item["fingerprint"] = fingerprint
            if bundle is not None:
                item["bundle"] = str(bundle.relative_to(ROOT))
                metrics = json.loads((bundle / "metrics.json").read_text())
                test_metrics = (
                    json.loads((bundle / "metrics_test.json").read_text())
                    if (bundle / "metrics_test.json").exists()
                    else {"models": {}}
                )
                for model_name, value in metrics["models"].items():
                    item["models"].append(
                        {
                            "name": model_name,
                            "meaning": value["meaning"],
                            "val": value["validation"],
                            "test": test_metrics["models"].get(model_name),
                            "val_periods": value["validation_periods"]["spread"],
                        }
                    )
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            item["error"] = f"{type(exc).__name__}: {exc}"
        entities = ROOT / "data" / "canonical" / name / "entities.parquet"
        if entities.exists():
            con = storage.connect()
            try:
                scan = storage.scan(entities)
                lower = con.execute(f"SELECT min(start_ts) FROM {scan} WHERE split = 'test'").fetchall()[0][0]
            finally:
                con.close()
            if lower is not None:
                step = 600 if prof["grouping"]["mode"] == "session" else 3 * 3600
                start = ((lower + 4 * 3600) // 3600) * 3600
                item["default_from"] = pd.to_datetime(start, unit="s").strftime("%Y-%m-%d %H:%M:%S")
                item["default_to"] = pd.to_datetime(start + step, unit="s").strftime("%Y-%m-%d %H:%M:%S")
        results.append(item)
    return results


def query(body: dict):
    from logpulse.agents.day2 import PredictionAgent

    prof_path = _profiles()[body["dataset"]]

    def run(log):
        started = time.time()
        query_args = {
            "entities": body.get("entities") if body.get("mode") == "entities" else None,
            "t_from": body.get("from") if body.get("mode") != "entities" else None,
            "t_to": body.get("to") if body.get("mode") != "entities" else None,
            "model": body.get("model") or None,
            "now": body.get("now") or None,
            "use_llm": False,
            "limit": int(body.get("limit") or 15),
            "progress": log,
        }
        if body.get("use_llm"):
            from logpulse.agents.workflow_graph import run_workflow

            result = run_workflow(
                action="analysis",
                dataset=body["dataset"],
                profile_path=prof_path,
                query_args=query_args,
                use_llm=True,
                progress=log,
            )
        else:
            result = PredictionAgent().run(prof_path, **query_args)
        result["seconds"] = round(time.time() - started, 1)
        return result

    return start_job("query", run)


def ask_dataset(body: dict):
    dataset = str(body.get("dataset", ""))
    question = str(body.get("question", "")).strip()
    if dataset not in _profiles():
        raise KeyError(f"unknown dataset profile: {dataset}")
    if not question:
        raise ValueError("enter a question about this dataset's events")
    if len(question) > 2000:
        raise ValueError("question is too long (maximum 2,000 characters)")
    from logpulse.agents.dataset_advisor import DatasetAdvisorAgent

    return start_job(
        "dataset_advisor",
        lambda log: DatasetAdvisorAgent(dataset).run(question, progress=log),
    )


def events(dataset: str, entity: str, limit=300):
    directory = ROOT / "data" / "canonical" / dataset
    events_path = storage.scan(directory / "event_entity.parquet")
    event_table = storage.scan(directory / "events.parquet")
    con = storage.connect()
    try:
        frame = con.execute(
            f"""SELECT ev.event_id, ev.ts, ev.template_id, ev.severity_raw, ev.component, ev.body
            FROM {events_path} ee JOIN {event_table} ev USING (event_id)
            WHERE ee.entity_id = ? ORDER BY ev.ts, ev.seq LIMIT {int(limit)}""",
            [entity],
        ).df()
    finally:
        con.close()
    frame["time"] = pd.to_datetime(frame.ts, unit="s").dt.strftime("%Y-%m-%d %H:%M:%S")
    templates = {t["template_id"]: t for t in json.loads((directory / "templates.json").read_text())}
    try:
        from logpulse.core.describe import load_cached

        description_cache = load_cached(dataset)
    except (OSError, ValueError, TypeError):
        description_cache = {}
    frame["template_text"] = frame.template_id.map(
        lambda tid: templates.get(tid, {}).get("text", "(unseen in training)")
    )
    frame["description"] = frame.template_id.map(
        lambda tid: templates.get(tid, {}).get("description") or description_cache.get(tid, {}).get("description", "")
    )
    return frame.drop(columns=["ts"]).to_dict("records")


def parse_lines(body: dict):
    from logpulse.core import ingest
    from logpulse.core import profile as profile_module
    from logpulse.core.templating import Templater

    prof = profile_module.load(_profiles()[body["dataset"]])
    compiled = ingest._compile(prof)
    directory = ROOT / "data" / "canonical" / prof["dataset"]
    templater = Templater.load(directory / "templater.pkl")
    texts = {t["template_id"]: t["text"] for t in json.loads((directory / "templates.json").read_text())}
    rows = []
    for line in [item for item in body.get("lines", "").splitlines() if item.strip()][:200]:
        row: dict = {"line": line}
        match = compiled["line"].match(line)
        if not match:
            row["error"] = "line does not match the profile's regex (would go to rejects.tsv)"
            rows.append(row)
            continue
        groups = match.groupdict(default="")
        timestamp = ingest._ts(groups, compiled["ts"], {})
        body_text = groups.get(compiled["body"], "") or ""
        masked_key, params = ingest.mask_message(body_text, compiled)
        template_id = templater.assign(masked_key)
        if compiled["key_rx"] is not None:
            keys = list(dict.fromkeys(compiled["key_rx"].findall(body_text)))
        else:
            keys = [groups.get(compiled["key_field"], "")]
        grouping = prof["grouping"]
        entities = (
            [f"{key}@{(timestamp // int(grouping['window_s'])) * int(grouping['window_s'])}" for key in keys]
            if grouping["mode"] == "window"
            else keys
        )
        row.update(
            {
                "fields": {key: value for key, value in groups.items() if key != compiled["body"]},
                "timestamp": timestamp,
                "time": (
                    pd.to_datetime(timestamp, unit="s").strftime("%Y-%m-%d %H:%M:%S")
                    if timestamp >= 0
                    else "unparseable"
                ),
                "body": body_text,
                "masked_key": masked_key,
                "params": params,
                "template_id": template_id,
                "template_text": texts.get(template_id, "(no match: unseen)"),
                "entities": entities,
                "label_field": compiled["label"],
                "label_value": groups.get(compiled["label"]) if compiled["label"] else None,
            }
        )
        rows.append(row)
    return {"dataset": prof["dataset"], "mode": prof["grouping"]["mode"], "rows": rows}


def sample_lines(dataset: str, n=8):
    from logpulse.core import profile as profile_module

    prof = profile_module.load(_profiles()[dataset])
    lines = []
    with open(_raw(prof), "rb") as stream:
        for index, raw in enumerate(stream):
            if index >= n:
                break
            lines.append(raw.decode("utf-8", "replace").rstrip("\n"))
    return lines


def browse_path(raw_path=""):
    path = Path(raw_path) if raw_path else ROOT
    path = path if path.is_absolute() else ROOT / path
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"path not found: {path}")
    if path.is_file():
        path = path.parent

    root_resolved = ROOT.resolve()

    def shown(candidate: Path) -> str:
        try:
            return str(candidate.relative_to(root_resolved)) or "."
        except ValueError:
            return str(candidate)

    entries = []
    for child in sorted(path.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower())):
        if child.name.startswith("."):
            continue
        if child.is_dir():
            entries.append({"name": child.name, "path": shown(child), "kind": "directory"})
        elif child.suffix.lower() in {".log", ".txt", ".csv"}:
            entries.append(
                {
                    "name": child.name,
                    "path": shown(child),
                    "kind": "file",
                    "bytes": child.stat().st_size,
                }
            )
    parent = shown(path.parent) if path != ROOT else None
    return {"current": shown(path), "parent": parent, "entries": entries}


def metrics(dataset: str):
    from logpulse.core import profile as profile_module
    from logpulse.core.onboard import find_bundle

    prof = profile_module.load(_profiles()[dataset])
    bundle, fingerprint, _parts = find_bundle(dataset, _raw(prof), prof)
    if bundle is None:
        return {"dataset": dataset, "bundle": None, "fingerprint": fingerprint}
    metrics_json = json.loads((bundle / "metrics.json").read_text())
    feature_stats = (
        json.loads((bundle / "feature_stats.json").read_text()) if (bundle / "feature_stats.json").exists() else {}
    )
    for value in feature_stats.values():
        value.pop("template_freq_train", None)
    templates = json.loads((bundle / "templates.json").read_text())
    try:
        from logpulse.core.describe import load_cached

        description_cache = load_cached(dataset)
        for template in templates:
            if not template.get("description"):
                template["description"] = description_cache.get(template["template_id"], {}).get("description", "")
    except (OSError, ValueError, TypeError):
        pass
    trees = {path.stem: path.read_text() for path in sorted((bundle / "trees").glob("*.txt"))}
    selection_path = bundle / "feature_selection.json"
    selection = json.loads(selection_path.read_text()) if selection_path.exists() else {}
    selection_summary = {
        spec: {
            key: report.get(key)
            for key in (
                "method",
                "rows",
                "candidate_count",
                "selected_count",
                "selected_features",
                "constant_features_dropped",
                "correlation_threshold",
                "high_correlation_pairs_dropped",
                "feature_statistics",
                "describe_sample",
                "mode_sample",
            )
        }
        for spec, report in selection.items()
    }
    return {
        "dataset": dataset,
        "bundle": str(bundle.relative_to(ROOT)),
        "fingerprint": fingerprint,
        "fingerprint_parts": _parts,
        "label_check": metrics_json.get("label_check"),
        "label_info": metrics_json.get("label_info"),
        "feature_stats": feature_stats,
        "feature_selection": selection_summary,
        "templates": templates,
        "trees": trees,
        "drift_reference": (
            json.loads((bundle / "drift_reference.json").read_text())
            if (bundle / "drift_reference.json").exists()
            else None
        ),
    }


class _Log(io.StringIO):
    def __init__(self, job):
        super().__init__()
        self.job = job

    def write(self, text):
        _record_job_log(self.job, text)
        return len(text)


def _record_job_log(job: dict, message) -> None:
    stamp = time.strftime("%H:%M:%S")
    for line in str(message).splitlines():
        if not line.strip():
            continue
        rendered = f"{stamp}  {line.rstrip()}"
        job["log"].append(rendered)
        if len(job["log"]) > 5000:
            del job["log"][:1000]
        try:
            path = job.get("log_file")
            if path:
                with open(path, "a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"time": stamp, "message": line.rstrip()}, ensure_ascii=False) + "\n")
        except OSError as exc:
            job["persistent_log_error"] = type(exc).__name__


def start_job(kind: str, fn):
    job_id = uuid.uuid4().hex[:8]
    log_dir = ROOT / ".cache" / "job_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    job = {
        "id": job_id,
        "kind": kind,
        "status": "running",
        "log": [],
        "result": None,
        "log_file": str(log_dir / f"{job_id}.jsonl"),
        "started": time.time(),
    }
    _record_job_log(job, f"{kind} job started; persistent trace: .cache/job_logs/{job_id}.jsonl")
    JOBS[job_id] = job

    def run():
        try:
            with redirect_stdout(_Log(job)):
                job["result"] = fn(lambda message: _record_job_log(job, message))
            job["status"] = "done"
        except Exception as exc:
            job["status"] = "error"
            _record_job_log(job, f"{type(exc).__name__}: {exc}")
            _record_job_log(job, traceback.format_exc(limit=3))
        _record_job_log(job, f"{kind} job finished with status={job['status']}")
        job["seconds"] = round(time.time() - job["started"], 1)

    threading.Thread(target=run, daemon=True).start()
    public_job = {key: value for key, value in job.items() if key != "log_file"}
    public_job["persistent_log_url"] = f"/api/job-logs/{job_id}"
    return public_job


def onboard_job(body: dict):
    from logpulse.agents.workflow_graph import run_workflow
    from logpulse.core import profile as profile_module

    path = _profiles()[body["dataset"]]
    prof = profile_module.load(path)
    return start_job(
        "onboard",
        lambda log: run_workflow(
            action="onboard",
            dataset=body["dataset"],
            raw_path=_raw(prof),
            profile_path=path,
            force=bool(body.get("force")),
            progress=log,
        ),
    )


def eda_summary(dataset: str):
    if dataset not in _profiles():
        raise KeyError(f"unknown dataset profile: {dataset}")
    from logpulse.agents.day2 import EDAAgent
    from logpulse.core.paths import canonical_dir

    directory = canonical_dir(dataset)
    stamp_path = directory / "fingerprint.json"
    try:
        fingerprint = json.loads(stamp_path.read_text()).get("fingerprint")
    except (OSError, ValueError, TypeError):
        fingerprint = None
    if not fingerprint:
        parts = []
        for name in ("events.parquet", "entities.parquet", "event_entity.parquet"):
            path = directory / name
            stat = path.stat()
            parts.append((name, stat.st_size, stat.st_mtime_ns))
        import hashlib

        fingerprint = hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]
    cache_path = directory / f"eda_summary_{fingerprint}.json"
    with LOCK:
        cache_lock = EDA_LOCKS.setdefault(f"{dataset}:{fingerprint}", threading.Lock())
    with cache_lock:
        if cache_path.is_file():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("eda_cache_version") == EDA_CACHE_VERSION and isinstance(cached.get("tool_calls"), list):
                cached["eda_cache"] = "reused"
                return cached
        summary = EDAAgent().run(dataset)
        summary["fingerprint"] = fingerprint
        summary["eda_cache_version"] = EDA_CACHE_VERSION
        summary["eda_cache"] = "computed"
        temporary_path = cache_path.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
        temporary_path.write_text(json.dumps(summary, ensure_ascii=False, default=str), encoding="utf-8")
        temporary_path.replace(cache_path)
        return summary


def draft_job(body: dict):
    from logpulse.core.profile_draft import draft_profile

    path = Path(body["path"])
    path = path if path.is_absolute() else ROOT / path
    if not path.exists() or not (path.is_file() or path.is_dir()):
        raise FileNotFoundError(f"file or dataset directory not found: {path}")
    return start_job(
        "draft",
        lambda log: draft_profile(
            path,
            body["dataset"],
            label_file=body.get("label_file") or None,
        ),
    )


def approve_profile(dataset: str):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", dataset):
        raise ValueError("dataset name must contain only letters, numbers, underscore, or hyphen")
    draft = (PROFILES / "drafts" / f"{dataset}.json").resolve()
    draft.relative_to((PROFILES / "drafts").resolve())
    if not draft.is_file():
        raise FileNotFoundError(f"profile draft not found: {dataset}")
    prof = json.loads(draft.read_text())
    meta = prof.get("draft_meta", {})
    if not meta.get("onboardable_with_current_ingest"):
        raise ValueError(
            "this draft is not ready for onboarding; add/fix its labels, timestamp format, or grouping first"
        )
    labels = prof.get("label_source", {})
    if labels.get("type") == "file":
        label_path = Path(labels.get("path", ""))
        label_path = label_path if label_path.is_absolute() else ROOT / label_path
        if not label_path.is_file():
            raise FileNotFoundError(f"label file referenced by draft is missing: {label_path}")
    target = PROFILES / f"{dataset}.json"
    if target.exists():
        raise FileExistsError(f"profile already exists: {target.relative_to(ROOT)}")
    prof["status"] = "approved by user"
    target.write_text(json.dumps(prof, indent=2))
    from logpulse.core import profile as profile_module

    profile_module.load(target)
    return {
        "dataset": dataset,
        "profile": str(target.relative_to(ROOT)),
        "next_step": "Select this dataset in Onboard / bundle to train its prediction model.",
    }


DRAFT_SOURCES = [
    "data/raw/HDFS_v1/HDFS.log",
    "data/raw/BGL/BGL.log",
    "data/raw/Zookeeper/Zookeeper.log",
    "data/raw/OpenSSH/SSH.log",
    "data/raw/Linux/Linux.log",
    "data/raw/Apache/Apache.log",
    "data/raw/HealthApp/HealthApp.log",
    "data/raw/Proxifier/Proxifier.log",
    "data/raw/HPC/HPC.log",
    "data/raw/Mac/Mac.log",
]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code: int, obj, content_type="application/json"):
        data = obj if isinstance(obj, (bytes, bytearray)) else json.dumps(obj, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _err(self, exc):
        self._send(400, {"error": f"{type(exc).__name__}: {exc}"})

    def do_GET(self):
        url = urlparse(self.path)
        query_args = {key: values[0] for key, values in parse_qs(url.query).items()}
        try:
            if url.path in ("/", "/index.html"):
                return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/datasets":
                return self._send(
                    200,
                    {
                        "datasets": datasets(),
                        "draft_sources": [source for source in DRAFT_SOURCES if (ROOT / source).exists()],
                    },
                )
            if url.path == "/api/events":
                return self._send(
                    200,
                    {"events": events(query_args["dataset"], query_args["entity"], int(query_args.get("limit", 100)))},
                )
            if url.path == "/api/sample":
                return self._send(200, {"lines": sample_lines(query_args["dataset"], int(query_args.get("n", 8)))})
            if url.path == "/api/browse":
                return self._send(200, browse_path(query_args.get("path", "")))
            if url.path == "/api/metrics":
                return self._send(200, metrics(query_args["dataset"]))
            if url.path == "/api/eda":
                return self._send(200, eda_summary(query_args["dataset"]))
            if url.path.startswith("/api/jobs/"):
                job = JOBS.get(url.path.rsplit("/", 1)[-1])
                if not job:
                    return self._send(404, {"error": "no such job"})
                public_job = {key: value for key, value in job.items() if key != "log_file"}
                public_job["persistent_log_url"] = f"/api/job-logs/{job['id']}"
                return self._send(200, public_job)
            if url.path.startswith("/api/job-logs/"):
                job_id = url.path.rsplit("/", 1)[-1]
                if not re.fullmatch(r"[a-f0-9]{8}", job_id):
                    return self._send(400, {"error": "invalid job id"})
                path = ROOT / ".cache" / "job_logs" / f"{job_id}.jsonl"
                if not path.is_file():
                    return self._send(404, {"error": "no persistent log for this job"})
                return self._send(200, {"id": job_id, "log": path.read_text(encoding="utf-8").splitlines()})
            self._send(404, {"error": "not found"})
        except Exception as exc:
            self._err(exc)

    def do_POST(self):
        url = urlparse(self.path)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            if url.path == "/api/query":
                return self._send(200, query(body))
            if url.path == "/api/ask":
                return self._send(200, ask_dataset(body))
            if url.path == "/api/parse":
                return self._send(200, parse_lines(body))
            if url.path == "/api/onboard":
                return self._send(200, onboard_job(body))
            if url.path == "/api/draft":
                return self._send(200, draft_job(body))
            if url.path == "/api/approve-profile":
                return self._send(200, approve_profile(body["dataset"]))
            self._send(404, {"error": "not found"})
        except Exception as exc:
            self._err(exc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"LogPulse app on http://127.0.0.1:{args.port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
