import json

from logpulse.app import server


class ImmediateThread:
    def __init__(self, target, daemon=None):
        self.target = target

    def start(self):
        self.target()


def run_job(tmp_path, monkeypatch, work):
    monkeypatch.setattr(server, "ROOT", tmp_path)
    monkeypatch.setattr(server, "JOBS", {})
    monkeypatch.setattr(server.threading, "Thread", ImmediateThread)
    job = server.start_job("test", work)
    return server.JOBS[job["id"]]


def test_start_job_records_result_and_persistent_log(tmp_path, monkeypatch):
    def work(log):
        log("working")
        return {"ok": True}

    saved = run_job(tmp_path, monkeypatch, work)
    assert saved["status"] == "done"
    assert saved["result"] == {"ok": True}
    assert any("working" in line for line in saved["log"])
    log_path = tmp_path / ".cache" / "job_logs" / f"{saved['id']}.jsonl"
    records = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert any(record.get("message") == "working" for record in records)


def test_start_job_records_failure_without_claiming_success(tmp_path, monkeypatch):
    def work(_log):
        raise RuntimeError("expected test failure")

    saved = run_job(tmp_path, monkeypatch, work)
    assert saved["status"] == "error"
    assert saved["result"] is None
    assert any("expected test failure" in line for line in saved["log"])


def test_invalid_profiles_are_skipped_with_diagnostic(tmp_path, monkeypatch, capsys):
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "valid.json").write_text(json.dumps({"dataset": "valid"}))
    (profiles / "invalid.json").write_text("{not json")
    monkeypatch.setattr(server, "PROFILES", profiles)
    assert server._profiles() == {"valid": profiles / "valid.json"}
    assert "skipping invalid profile" in capsys.readouterr().out
