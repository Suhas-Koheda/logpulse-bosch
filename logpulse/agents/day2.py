"""Named Day 2 agents with inspectable, per-agent Python tool registries."""

from __future__ import annotations

from pathlib import Path

from logpulse.core import storage

from .tool_registry import ToolRegistry


class _CanonicalEventStats:
    """Lazy, bounded-memory descriptive statistics over the full canonical table."""

    def __init__(self, dataset):
        from logpulse.core.paths import canonical_dir

        self.dataset = dataset
        self.directory = canonical_dir(dataset)
        self.events = self.directory / "events.parquet"
        if not self.events.is_file():
            raise FileNotFoundError(f"canonical events table missing for {dataset}: {self.events}")
        self._stats = None
        con = storage.connect()
        try:
            schema = con.execute(f"DESCRIBE SELECT * FROM {storage.scan(self.events)}").fetchall()
            self.columns = [(str(name), str(kind)) for name, kind, *_ in schema]
            self.numeric = [
                name
                for name, kind in self.columns
                if any(x in kind.upper() for x in ("INT", "FLOAT", "DOUBLE", "DECIMAL"))
                and "INTERVAL" not in kind.upper()
            ]
            self.rows, self.first_event_ts, self.last_event_ts = con.execute(
                f"SELECT count(*), min(ts), max(ts) FROM {storage.scan(self.events)}"
            ).fetchone()
            self.rows = int(self.rows)
        finally:
            con.close()

    @staticmethod
    def _path(path):
        return path.as_posix().replace("'", "''")

    @staticmethod
    def _ident(name):
        return '"' + name.replace('"', '""') + '"'

    def _calculate(self):
        if self._stats is not None:
            return self._stats
        source = storage.scan(self.events)
        con = storage.connect()
        try:
            describe = {}
            numeric_distinct = {}
            category_meta = {}
            all_columns = [name for name, _ in self.columns]
            categorical_columns = [name for name in all_columns if name not in set(self.numeric)]
            aggregate_exprs = ["count(*)"]
            if self.numeric:
                metrics = ("count", "mean", "std", "min", "25%", "50%", "75%", "max")
                for col in self.numeric:
                    q = self._ident(col)
                    aggregate_exprs.extend(
                        (
                            f"count({q})",
                            f"avg({q})",
                            f"stddev_samp({q})",
                            f"min({q})",
                            f"quantile_cont({q}, 0.25)",
                            f"quantile_cont({q}, 0.5)",
                            f"quantile_cont({q}, 0.75)",
                            f"max({q})",
                            f"approx_count_distinct({q})",
                        )
                    )
            aggregate_exprs.extend(f"count({self._ident(col)})" for col in all_columns)
            aggregate_exprs.extend(
                f"approx_count_distinct(CAST({self._ident(col)} AS VARCHAR))" for col in categorical_columns
            )
            values = con.execute(f"SELECT {', '.join(aggregate_exprs)} FROM {source}").fetchone()
            if self.numeric:
                for index, col in enumerate(self.numeric):
                    offset_base = 1 + index * 9
                    describe[col] = {
                        metric: (
                            None
                            if values[offset_base + offset] is None
                            else (
                                int(values[offset_base + offset])
                                if offset == 0
                                else float(values[offset_base + offset])
                            )
                        )
                        for offset, metric in enumerate(metrics)
                    }
                    numeric_distinct[col] = int(values[offset_base + 8] or 0)
            rows_total = int(values[0])
            missing_start = 1 + 9 * len(self.numeric)
            missingness = {col: rows_total - int(values[missing_start + i]) for i, col in enumerate(all_columns)}
            category_start = missing_start + len(all_columns)
            category_meta = {col: int(values[category_start + i] or 0) for i, col in enumerate(categorical_columns)}

            numeric_mode = {}
            for col in self.numeric:
                q = self._ident(col)
                distinct = numeric_distinct[col]
                if self.rows and distinct / self.rows > 0.5:
                    numeric_mode[col] = "No unique mode (high-cardinality column)"
                else:
                    row = con.execute(
                        f"SELECT {q}, count(*) AS n FROM {source} WHERE {q} IS NOT NULL "
                        f"GROUP BY {q} ORDER BY n DESC, {q} LIMIT 1"
                    ).fetchone()
                    numeric_mode[col] = row[0] if row else None

            numeric_corr = {}
            corr_exprs = [
                f"corr({self._ident(left)}, {self._ident(right)})" for left in self.numeric for right in self.numeric
            ]
            corr_values = con.execute(f"SELECT {', '.join(corr_exprs)} FROM {source}").fetchone() if corr_exprs else []
            corr_index = 0
            for left in self.numeric:
                numeric_corr[left] = {}
                for right in self.numeric:
                    value = corr_values[corr_index]
                    corr_index += 1
                    numeric_corr[left][right] = None if value is None else float(value)

            categorical = {}
            numeric_set = set(self.numeric)
            for col, _kind in self.columns:
                if col in numeric_set:
                    continue
                q = self._ident(col)
                missing = missingness[col]
                nonmissing, distinct = rows_total - missing, category_meta[col]
                high_cardinality = bool(nonmissing and distinct / nonmissing > 0.5)
                top_values = []
                mode = None
                if not high_cardinality:
                    rows = con.execute(
                        f"SELECT CAST({q} AS VARCHAR) AS value, count(*) AS n FROM {source} "
                        f"WHERE {q} IS NOT NULL GROUP BY value ORDER BY n DESC, value LIMIT 8"
                    ).fetchall()
                    top_values = [{"value": str(value), "count": int(n)} for value, n in rows]
                    mode = top_values[0]["value"] if top_values else None
                categorical[col] = {
                    "distinct_estimate": distinct,
                    "distinct_method": "DuckDB approx_count_distinct",
                    "missing": missing,
                    "mode": mode,
                    "top_values": top_values,
                    "high_cardinality": high_cardinality,
                }
            self._stats = {
                "numeric_describe": describe,
                "numeric_mode": numeric_mode,
                "numeric_correlation": numeric_corr,
                "categorical_profile": categorical,
                "missingness": missingness,
            }
            return self._stats
        finally:
            con.close()

    def describe_numeric(self):
        return self._calculate()["numeric_describe"]

    def numeric_modes(self):
        return self._calculate()["numeric_mode"]

    def numeric_correlations(self):
        return self._calculate()["numeric_correlation"]

    def category_profile(self):
        return self._calculate()["categorical_profile"]

    def missing_values(self):
        return self._calculate()["missingness"]


class EDAAgent:
    """Read-only summaries over already-built canonical tables."""

    name = "eda"

    def __init__(self):
        self.registry = ToolRegistry(self.name)
        self.registry.register(
            "describe_numeric_columns",
            "Return full-table describe statistics for numeric canonical-event columns.",
            self._describe_numeric_columns,
        )
        self.registry.register(
            "numeric_mode",
            "Return full-table modes where a meaningful repeated numeric value exists.",
            self._numeric_mode,
        )
        self.registry.register(
            "numeric_correlation_matrix",
            "Return a full-table correlation matrix for numeric canonical-event columns.",
            self._numeric_correlation_matrix,
        )
        self.registry.register(
            "categorical_column_profile",
            "Report full-table cardinality estimates and common categorical values.",
            self._categorical_column_profile,
        )
        self.registry.register(
            "missingness_report", "Count missing values across every canonical event row.", self._missingness_report
        )
        self.registry.register(
            "training_feature_recommendations",
            "Select nonconstant, low-redundancy model features using training rows only.",
            self._training_feature_recommendations,
        )

    @property
    def tools(self):
        return self.registry.describe()

    @staticmethod
    def _tables(dataset):
        from logpulse.core.paths import canonical_dir

        d = canonical_dir(dataset)
        events, entities, links = d / "events.parquet", d / "entities.parquet", d / "event_entity.parquet"
        if not events.exists() or not entities.exists() or not links.exists():
            raise FileNotFoundError(f"{dataset} has no canonical tables; onboard it first")
        return storage.connect(), events, entities, links

    def _training_frame(self, dataset: str):
        # Kept under its historic name for workflow compatibility. It returns a
        # lazy DuckDB-backed source; no event rows are materialized in pandas.
        return _CanonicalEventStats(dataset)

    def _describe_numeric_columns(self, frame):
        if isinstance(frame, _CanonicalEventStats):
            return frame.describe_numeric()
        numeric = frame.select_dtypes(include=["number", "bool"])
        if numeric.empty:
            return {}
        result = numeric.describe()
        return result.astype(object).where(result.notna(), None).to_dict()

    def _numeric_mode(self, frame):
        if isinstance(frame, _CanonicalEventStats):
            return frame.numeric_modes()
        import pandas as pd

        numeric = frame.select_dtypes(include=["number", "bool"])
        if numeric.empty:
            return {}
        modes = numeric.mode(dropna=True)
        if modes.empty:
            return {}
        return {
            str(name): (
                None
                if pd.isna(modes.iloc[0][name])
                else modes.iloc[0][name].item()
                if hasattr(modes.iloc[0][name], "item")
                else modes.iloc[0][name]
            )
            for name in numeric.columns
        }

    def _numeric_correlation_matrix(self, frame):
        if isinstance(frame, _CanonicalEventStats):
            return frame.numeric_correlations()
        numeric = frame.select_dtypes(include=["number", "bool"])
        if numeric.shape[1] <= 1:
            return {}
        result = numeric.corr()
        return result.astype(object).where(result.notna(), None).to_dict()

    def _categorical_column_profile(self, frame, top_n: int = 8):
        if isinstance(frame, _CanonicalEventStats):
            return frame.category_profile()
        from logpulse.core.eda import describe_frame

        return describe_frame(frame, top_categories=top_n)["categorical_profile"]

    def _missingness_report(self, frame):
        if isinstance(frame, _CanonicalEventStats):
            return frame.missing_values()
        return {str(name): int(count) for name, count in frame.isna().sum().items()}

    @staticmethod
    def _training_feature_recommendations(matrix, feature_names):
        from logpulse.core.eda import select_training_features

        return select_training_features(matrix, feature_names)

    def run(self, dataset: str) -> dict:
        from logpulse.core.paths import canonical_dir

        con, _events, entities, _ = self._tables(dataset)
        d = canonical_dir(dataset)
        try:
            split_counts = dict(
                con.execute(
                    f"SELECT split, count(*) FROM {storage.scan(entities)} GROUP BY split ORDER BY split"
                ).fetchall()
            )
        finally:
            con.close()
        source = self._training_frame(dataset)
        tools = self.registry
        tool_outputs = []

        def call(name, *args):
            spec = tools._tools[name]
            value = tools.invoke(name, *args)
            tool_outputs.append({"name": name, "description": spec.description, "output": value})
            return value

        return {
            "agent": self.name,
            "dataset": dataset,
            "events": source.rows,
            "first_event_ts": source.first_event_ts,
            "last_event_ts": source.last_event_ts,
            "entities_by_split": split_counts,
            "rows_analyzed": source.rows,
            "numeric_describe": call("describe_numeric_columns", source),
            "numeric_mode": call("numeric_mode", source),
            "numeric_correlation": call("numeric_correlation_matrix", source),
            "categorical_profile": call("categorical_column_profile", source),
            "missingness": call("missingness_report", source),
            "tool_calls": tool_outputs,
            "labels_read": False,
            "raw_file_reread": False,
            "sample_source": str(d / "events.parquet"),
            "sample_split": "all canonical events",
        }


class ModelTrainingAgent:
    """Training and bundle creation remain explicit onboarding actions."""

    name = "model_training"

    def __init__(self):
        self.registry = ToolRegistry(self.name)
        self.registry.register(
            "validate_onboarding_inputs",
            "Check the selected profile and raw log exist before onboarding.",
            self._validate_inputs,
        )
        self.registry.register(
            "train_and_freeze_bundle", "Run onboarding and freeze a fingerprinted model bundle.", self._train
        )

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
        self.registry.register(
            "score_frozen_query",
            "Score selected entities or a time range with the existing frozen bundle.",
            self._score,
        )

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
        self.registry.register(
            "group_related_entities", "Group nearby entities using pairwise shared-template evidence.", self._correlate
        )

    @property
    def tools(self):
        return self.registry.describe()

    @staticmethod
    def _correlate(entities, event_rows, *, context_entities=None, window_s=600):
        from logpulse.core.correlation_agent import correlate

        return correlate(entities, event_rows, context_entities=context_entities, window_s=window_s)

    def run(self, entities, event_rows, *, context_entities=None, window_s=600):
        return self.registry.invoke(
            "group_related_entities", entities, event_rows, context_entities=context_entities, window_s=window_s
        )


class RecommendationAgent:
    """Create a next step from prediction, correlation, drift, and optional advisor output."""

    name = "recommendation"

    def __init__(self):
        self.registry = ToolRegistry(self.name)
        self.registry.register(
            "recommend_next_step",
            "Build a cautious recommendation from model, correlation, and drift evidence.",
            self._recommend,
        )

    @property
    def tools(self):
        return self.registry.describe()

    @staticmethod
    def _recommend(entity, correlation_group=None, drift=None, llm_recommendation=None):
        from logpulse.core.recommendation_agent import recommend

        return recommend(entity, correlation_group, drift, llm_recommendation)

    def run(self, entity, correlation_group=None, drift=None, llm_recommendation=None):
        return self.registry.invoke("recommend_next_step", entity, correlation_group, drift, llm_recommendation)
