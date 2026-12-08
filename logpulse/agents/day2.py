"""Named Day 2 agents. Each owns one bounded job and returns inspectable evidence."""
from __future__ import annotations


class EDAAgent:
    """Summarize an already-built canonical dataset without rereading raw logs or labels."""
    name = "eda"

    def run(self, dataset: str) -> dict:
        import duckdb
        from logpulse.core.paths import canonical_dir
        d = canonical_dir(dataset)
        events, entities = d / "events.parquet", d / "entities.parquet"
        if not events.exists() or not entities.exists():
            raise FileNotFoundError(f"{dataset} has no canonical tables; onboard it first")
        con = duckdb.connect()
        n_events, first_ts, last_ts, n_templates = con.execute(
            f"SELECT count(*), min(ts), max(ts), count(DISTINCT template_id) FROM read_parquet('{events}')").fetchone()
        split_counts = dict(con.execute(
            f"SELECT split, count(*) FROM read_parquet('{entities}') GROUP BY split ORDER BY split").fetchall())
        top_templates = con.execute(
            f"SELECT template_id, count(*) AS n FROM read_parquet('{events}') GROUP BY 1 ORDER BY n DESC LIMIT 10").fetchall()
        severities = dict(con.execute(
            f"SELECT severity_raw, count(*) FROM read_parquet('{events}') GROUP BY 1 ORDER BY 1").fetchall())
        return {"agent": self.name, "dataset": dataset, "events": n_events, "templates": n_templates,
                "entities_by_split": split_counts, "first_event_ts": first_ts, "last_event_ts": last_ts,
                "severity_counts_descriptive_only": severities,
                "top_templates": [{"template_id": t, "events": n} for t, n in top_templates],
                "labels_read": False, "raw_file_reread": False}


class ModelTrainingAgent:
    name = "model_training"

    def run(self, raw_path, profile_path, *, force=False, log=print):
        from logpulse.core.onboard import onboard
        return onboard(raw_path, profile_path, force=force, log=log)


class PredictionAgent:
    name = "prediction"

    def run(self, profile_path, **query_args):
        from logpulse.core.query import run_query
        return run_query(profile_path, **query_args)


class CorrelationAgent:
    name = "correlation"

    def run(self, entities, event_rows, *, context_entities=None, window_s=600):
        from logpulse.core.correlation_agent import correlate
        return correlate(entities, event_rows, context_entities=context_entities, window_s=window_s)


class RecommendationAgent:
    name = "recommendation"

    def run(self, entity, correlation_group=None, drift=None, llm_recommendation=None):
        from logpulse.core.recommendation_agent import recommend
        return recommend(entity, correlation_group, drift, llm_recommendation)
