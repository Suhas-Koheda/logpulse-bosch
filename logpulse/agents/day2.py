"""Named Day 2 agents with inspectable, per-agent Python tool registries."""
from __future__ import annotations

from pathlib import Path

from .tool_registry import ToolRegistry


class EDAAgent:
    """Read-only summaries over already-built canonical tables."""
    name = "eda"

    def __init__(self):
        self.registry = ToolRegistry(self.name)
        self.registry.register("summarize_dataset", "Count canonical events, templates, time span, entities by split, and severities.",
                               self._summarize_dataset)
        self.registry.register("rank_templates", "Return the most frequent templates from canonical events.",
                               self._rank_templates)

    @property
    def tools(self):
        return self.registry.describe()

    @staticmethod
    def _tables(dataset):
        import duckdb
        from logpulse.core.paths import canonical_dir
        d = canonical_dir(dataset)
        events, entities = d / "events.parquet", d / "entities.parquet"
        if not events.exists() or not entities.exists():
            raise FileNotFoundError(f"{dataset} has no canonical tables; onboard it first")
        return duckdb.connect(), events, entities

    def _summarize_dataset(self, dataset: str) -> dict:
        con, events, entities = self._tables(dataset)
        n_events, first_ts, last_ts, n_templates = con.execute(
            f"SELECT count(*), min(ts), max(ts), count(DISTINCT template_id) FROM read_parquet('{events}')").fetchone()
        split_counts = dict(con.execute(
            f"SELECT split, count(*) FROM read_parquet('{entities}') GROUP BY split ORDER BY split").fetchall())
        severities = dict(con.execute(
            f"SELECT severity_raw, count(*) FROM read_parquet('{events}') GROUP BY 1 ORDER BY 1").fetchall())
        return {"events": n_events, "templates": n_templates, "entities_by_split": split_counts,
                "first_event_ts": first_ts, "last_event_ts": last_ts,
                "severity_counts_descriptive_only": severities}

    def _rank_templates(self, dataset: str, limit: int = 10) -> list[dict]:
        con, events, _ = self._tables(dataset)
        rows = con.execute(
            f"SELECT template_id, count(*) AS n FROM read_parquet('{events}') GROUP BY 1 ORDER BY n DESC LIMIT ?",
            [max(1, min(int(limit), 100))]).fetchall()
        return [{"template_id": t, "events": n} for t, n in rows]

    def run(self, dataset: str) -> dict:
        summary = self.registry.invoke("summarize_dataset", dataset)
        top_templates = self.registry.invoke("rank_templates", dataset)
        return {"agent": self.name, "dataset": dataset, **summary, "top_templates": top_templates,
                "labels_read": False, "raw_file_reread": False}


class ModelTrainingAgent:
    """Training and bundle creation remain explicit onboarding actions."""
    name = "model_training"

    def __init__(self):
        self.registry = ToolRegistry(self.name)
        self.registry.register("validate_onboarding_inputs", "Check the selected profile and raw log exist before onboarding.",
                               self._validate_inputs)
        self.registry.register("train_and_freeze_bundle", "Run onboarding and freeze a fingerprinted model bundle.",
                               self._train)

    @property
    def tools(self):
        return self.registry.describe()

    @staticmethod
    def _validate_inputs(raw_path, profile_path):
        from logpulse.core import profile as P
        raw, profile = Path(raw_path), Path(profile_path)
        if not profile.is_file():
            raise FileNotFoundError(f"profile not found: {profile}")
        if not raw.is_file():
            raise FileNotFoundError(f"raw log file not found: {raw}")
        prof = P.load(profile)
        return {"dataset": prof["dataset"], "raw_path": str(raw), "profile_path": str(profile)}

    @staticmethod
    def _train(raw_path, profile_path, *, force=False, log=print):
        from logpulse.core.onboard import onboard
        return onboard(raw_path, profile_path, force=force, log=log)

    def run(self, raw_path, profile_path, *, force=False, log=print):
        self.registry.invoke("validate_onboarding_inputs", raw_path, profile_path)
        return self.registry.invoke("train_and_freeze_bundle", raw_path, profile_path, force=force, log=log)


class PredictionAgent:
    """Query frozen models only; query-time training is not exposed."""
    name = "prediction"

    def __init__(self):
        self.registry = ToolRegistry(self.name)
        self.registry.register("score_frozen_query", "Score selected entities or a time range with the existing frozen bundle.",
                               self._score)

    @property
    def tools(self):
        return self.registry.describe()

    @staticmethod
    def _score(profile_path, **query_args):
        from logpulse.core.query import run_query
        return run_query(profile_path, **query_args)

    def run(self, profile_path, **query_args):
        return self.registry.invoke("score_frozen_query", profile_path, **query_args)


class CorrelationAgent:
    """Correlate scored entities with nearby canonical event context."""
    name = "correlation"

    def __init__(self):
        self.registry = ToolRegistry(self.name)
        self.registry.register("group_related_entities", "Group nearby entities using pairwise shared-template evidence.",
                               self._correlate)

    @property
    def tools(self):
        return self.registry.describe()

    @staticmethod
    def _correlate(entities, event_rows, *, context_entities=None, window_s=600):
        from logpulse.core.correlation_agent import correlate
        return correlate(entities, event_rows, context_entities=context_entities, window_s=window_s)

    def run(self, entities, event_rows, *, context_entities=None, window_s=600):
        return self.registry.invoke("group_related_entities", entities, event_rows,
                                    context_entities=context_entities, window_s=window_s)


class RecommendationAgent:
    """Create a next step from prediction, correlation, drift, and optional advisor output."""
    name = "recommendation"

    def __init__(self):
        self.registry = ToolRegistry(self.name)
        self.registry.register("recommend_next_step", "Build a cautious recommendation from model, correlation, and drift evidence.",
                               self._recommend)

    @property
    def tools(self):
        return self.registry.describe()

    @staticmethod
    def _recommend(entity, correlation_group=None, drift=None, llm_recommendation=None):
        from logpulse.core.recommendation_agent import recommend
        return recommend(entity, correlation_group, drift, llm_recommendation)

    def run(self, entity, correlation_group=None, drift=None, llm_recommendation=None):
        return self.registry.invoke("recommend_next_step", entity, correlation_group, drift, llm_recommendation)
