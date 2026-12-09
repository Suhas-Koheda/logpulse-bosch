from logpulse.agents import workflow_graph
from logpulse.agents.day2 import ModelTrainingAgent, PredictionAgent


def test_analysis_route_scores_once_and_runs_correlation_and_recommendation(monkeypatch):
    calls = []

    def score(self, profile_path, **query_args):
        calls.append((profile_path, query_args))
        return {"selected": 0, "entities": [], "correlations": [], "models": []}

    def no_llm(*args, **kwargs):
        return None, []

    monkeypatch.setattr(PredictionAgent, "run", score)
    monkeypatch.setattr(workflow_graph, "_tool_agent", no_llm)
    result = workflow_graph.run_workflow(
        action="analysis",
        dataset="demo",
        profile_path="profiles/demo.json",
        query_args={"entities": [], "use_llm": False},
        use_llm=False,
    )
    assert len(calls) == 1
    assert calls[0][0] == "profiles/demo.json"
    assert calls[0][1]["entities"] == []
    assert calls[0][1]["use_llm"] is False
    assert result["agents"]["correlation"]["status"] == "complete"
    assert result["agents"]["recommendation"]["status"] == "complete"


def test_onboard_route_validates_then_trains_once(monkeypatch):
    calls = []

    monkeypatch.setattr(
        ModelTrainingAgent,
        "_validate_inputs",
        staticmethod(lambda raw, profile: calls.append(("validate", raw, profile))),
    )

    def fake_train(raw, profile, *, force=False, log=print):
        calls.append(("train", raw, profile, force))
        return {"status": "reused"}

    monkeypatch.setattr(ModelTrainingAgent, "_train", staticmethod(fake_train))
    result = workflow_graph.run_workflow(
        action="onboard",
        dataset="demo",
        raw_path="data/raw/demo.log",
        profile_path="profiles/demo.json",
        force=True,
    )
    assert calls == [
        ("validate", "data/raw/demo.log", "profiles/demo.json"),
        ("train", "data/raw/demo.log", "profiles/demo.json", True),
    ]
    assert result == {"status": "reused"}
