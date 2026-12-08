"""Named Day 2 agents with inspectable, per-agent Python tool registries."""
from __future__ import annotations

from pathlib import Path

from .tool_registry import ToolRegistry


class EDAAgent:
    """Read-only summaries over already-built canonical tables."""
    name = "eda"

    def __init__(self):
        self.registry = ToolRegistry(self.name)
        self.registry.register("describe_numeric_columns", "Return pandas describe statistics for numeric training-event columns.",
                               self._describe_numeric_columns)
        self.registry.register("numeric_mode", "Return the most frequent observed value for each numeric training-event column.",
                               self._numeric_mode)
        self.registry.register("numeric_correlation_matrix", "Return a df.corr-style matrix for numeric training-event columns.",
                               self._numeric_correlation_matrix)
        self.registry.register("categorical_column_profile", "Report cardinality and common values for categorical training-event columns.",
                               self._categorical_column_profile)
        self.registry.register("missingness_report", "Count missing values per sampled canonical event column.",
                               self._missingness_report)
        self.registry.register("training_feature_recommendations", "Select nonconstant, low-redundancy model features using training rows only.",
                               self._training_feature_recommendations)

    @property
    def tools(self):
        return self.registry.describe()

    @staticmethod
    def _tables(dataset):
        import duckdb
        from logpulse.core.paths import canonical_dir
        d = canonical_dir(dataset)
        events, entities, links = d / "events.parquet", d / "entities.parquet", d / "event_entity.parquet"
        if not events.exists() or not entities.exists() or not links.exists():
            raise FileNotFoundError(f"{dataset} has no canonical tables; onboard it first")
        return duckdb.connect(), events, entities, links

    def _training_frame(self, dataset: str, sample_size: int = 10000):
        import duckdb
        import pandas as pd
        con, events, entities, links = self._tables(dataset)
        schema = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{events}')").fetchall()
        # Analyze scalar columns generically. Nested payloads remain available in the canonical table,
        # but are not forced into pandas numeric/categorical statistics.
        scalar = [(name, kind) for name, kind, *_ in schema
                  if not any(token in str(kind).upper() for token in ("LIST", "STRUCT", "MAP", "UNION"))]
        cols = ", ".join(f'ev."{name.replace(chr(34), chr(34) * 2)}"' for name, _ in scalar)
        frame = con.execute(f"""SELECT DISTINCT {cols}
            FROM read_parquet('{events}') ev
            JOIN read_parquet('{links}') link USING (event_id)
            JOIN read_parquet('{entities}') entity USING (entity_id)
            WHERE entity.split = 'train'
            ORDER BY ev.seq LIMIT ?""", [max(1, min(int(sample_size), 50000))]).df()
        return frame

    def _describe_numeric_columns(self, frame):
        numeric = frame.select_dtypes(include=["number", "bool"])
        if numeric.empty:
            return {}
        result = numeric.describe()
        return result.astype(object).where(result.notna(), None).to_dict()

    def _numeric_mode(self, frame):
        import pandas as pd
        numeric = frame.select_dtypes(include=["number", "bool"])
        if numeric.empty:
            return {}
        modes = numeric.mode(dropna=True)
        if modes.empty:
            return {}
        return {str(name): (None if pd.isna(modes.iloc[0][name]) else modes.iloc[0][name].item()
                            if hasattr(modes.iloc[0][name], "item") else modes.iloc[0][name])
                for name in numeric.columns}

    def _numeric_correlation_matrix(self, frame):
        numeric = frame.select_dtypes(include=["number", "bool"])
        if numeric.shape[1] <= 1:
            return {}
        result = numeric.corr()
        return result.astype(object).where(result.notna(), None).to_dict()

    def _categorical_column_profile(self, frame, top_n: int = 8):
        from logpulse.core.eda import describe_frame
        return describe_frame(frame, top_categories=top_n)["categorical_profile"]

    def _missingness_report(self, frame):
        return {str(name): int(count) for name, count in frame.isna().sum().items()}

    @staticmethod
    def _training_feature_recommendations(matrix, feature_names):
        from logpulse.core.eda import select_training_features
        return select_training_features(matrix, feature_names)

    def run(self, dataset: str) -> dict:
        import duckdb
        from logpulse.core.paths import canonical_dir
        con, events, entities, _ = self._tables(dataset)
        d = canonical_dir(dataset)
        n_events, first_ts, last_ts = con.execute(
            f"SELECT count(*), min(ts), max(ts) FROM read_parquet('{events}')").fetchone()
        split_counts = dict(con.execute(
            f"SELECT split, count(*) FROM read_parquet('{entities}') GROUP BY split ORDER BY split").fetchall())
        frame = self._training_frame(dataset)
        tools = self.registry
        return {"agent": self.name, "dataset": dataset, "events": n_events,
                "first_event_ts": first_ts, "last_event_ts": last_ts,
                "entities_by_split": split_counts, "sample_rows": len(frame),
                "numeric_describe": tools.invoke("describe_numeric_columns", frame),
                "numeric_mode": tools.invoke("numeric_mode", frame),
                "numeric_correlation": tools.invoke("numeric_correlation_matrix", frame),
                "categorical_profile": tools.invoke("categorical_column_profile", frame),
                "missingness": tools.invoke("missingness_report", frame),
                "labels_read": False, "raw_file_reread": False,
                "sample_source": str(d / "events.parquet"), "sample_split": "train"}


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
