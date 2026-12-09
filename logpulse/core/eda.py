"""Dataset-agnostic descriptive analysis and training-only feature selection.

The feature selector reads only candidate feature values generated from the training
split. It never receives labels, validation rows, or test rows.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import scipy.sparse as sp


def _category_value(value):
    """Make nested canonical payloads safe for generic categorical statistics."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    try:
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)) and missing:
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (dict, list, tuple, set)):
        if isinstance(value, set):
            value = sorted(value, key=str)
        return json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            default=lambda item: (
                item.tolist()
                if isinstance(item, np.ndarray)
                else item.item()
                if isinstance(item, np.generic)
                else str(item)
            ),
        )
    return str(value)


def describe_frame(frame: pd.DataFrame, *, top_categories: int = 8) -> dict:
    """Return pandas-style describe/correlation plus bounded profiles for arbitrary columns."""
    primitive = frame.select_dtypes(include=["number", "bool", "object", "string", "category"])
    numeric = primitive.select_dtypes(include=["number", "bool"])
    categorical = primitive.select_dtypes(include=["object", "string", "category"])
    describe = numeric.describe().replace({np.nan: None}).to_dict() if not numeric.empty else {}
    corr = numeric.corr().replace({np.nan: None}).to_dict() if numeric.shape[1] > 1 else {}
    categories = {}
    for name in categorical.columns:
        # Canonical payload columns can contain arrays/lists/dicts; normalize
        # each cell to a stable scalar before nunique/value_counts hash it.
        values = categorical[name].astype(object).map(_category_value).dropna()
        nunique = int(values.nunique())
        categories[str(name)] = {
            "distinct": nunique,
            "missing": int(categorical[name].isna().sum()),
            "mode": str(values.mode(dropna=True).iloc[0])
            if not values.empty and not values.mode(dropna=True).empty
            else None,
            "top_values": [
                {"value": str(v), "count": int(n)} for v, n in values.value_counts().head(top_categories).items()
            ]
            if nunique <= max(top_categories * 20, len(values) * 0.5)
            else [],
            "high_cardinality": bool(len(values) and nunique / len(values) > 0.5),
        }
    return {
        "rows_sampled": len(primitive),
        "columns": [str(c) for c in primitive.columns],
        "missing_by_column": {str(c): int(n) for c, n in primitive.isna().sum().items()},
        "numeric_describe": describe,
        "numeric_correlation": corr,
        "categorical_profile": categories,
    }


def select_training_features(
    matrix,
    feature_names,
    *,
    correlation_threshold: float = 0.995,
    max_sample_rows: int = 10000,
    max_corr_features: int = 512,
) -> dict:
    """Describe candidate features and select nonconstant, low-redundancy columns.

    Selection is deterministic and unsupervised: variance and correlations are computed
    from training features only, so labels cannot influence it. Correlations are estimated
    on a deterministic row sample when needed. Columns outside the bounded correlation
    estimate are retained if nonconstant.
    """
    X = sp.csr_matrix(matrix, dtype=np.float64)
    names = [str(n) for n in feature_names]
    if X.shape[1] != len(names):
        raise ValueError("feature name count does not match matrix columns")
    if X.shape[0] == 0:
        raise ValueError("cannot select features from an empty training matrix")
    means = np.asarray(X.mean(axis=0)).ravel()
    second_moment = np.asarray(X.power(2).mean(axis=0)).ravel()
    std = np.sqrt(np.maximum(0.0, second_moment - means**2))
    nonzero_share = np.asarray((X != 0).mean(axis=0)).ravel()
    active = np.flatnonzero(std > 1e-12)

    if not len(active):
        # Keep the original candidate set so model training raises its normal
        # informative error instead of receiving an invalid zero-column matrix.
        active = np.arange(X.shape[1], dtype=np.int64)
        selected = active.copy()
        constant_dropped = []
    else:
        selected = active.copy()
        constant_dropped = sorted(set(range(X.shape[1])) - set(active.tolist()))

    sample_rows = np.linspace(0, X.shape[0] - 1, min(X.shape[0], max_sample_rows), dtype=np.int64)
    report_cols = active
    if len(report_cols) > max_corr_features:
        report_cols = np.argsort(-std[report_cols], kind="stable")[:max_corr_features]
        report_cols = active[report_cols]
    sample = X[sample_rows][:, report_cols].toarray()
    frame = pd.DataFrame(sample, columns=[names[i] for i in report_cols])
    descriptive = frame.describe(percentiles=[0.25, 0.5, 0.75]).replace({np.nan: None}).to_dict()
    modes = frame.mode(dropna=True)
    sampled_modes = (
        {str(name): (None if pd.isna(modes.iloc[0][name]) else float(modes.iloc[0][name])) for name in frame.columns}
        if not modes.empty
        else {}
    )

    dropped_correlated = []
    correlation_pairs = []
    correlation_cols = report_cols
    if len(correlation_cols) > 1:
        corr = frame.corr().fillna(0.0).to_numpy()
        order = np.argsort(-std[correlation_cols], kind="stable")
        keep_local = []
        for local in order:
            redundant_with = next((k for k in keep_local if abs(corr[local, k]) >= correlation_threshold), None)
            if redundant_with is None:
                keep_local.append(int(local))
            else:
                drop_idx, keep_idx = int(correlation_cols[local]), int(correlation_cols[redundant_with])
                dropped_correlated.append(drop_idx)
                correlation_pairs.append(
                    {
                        "feature": names[drop_idx],
                        "retained_feature": names[keep_idx],
                        "correlation": round(float(corr[local, redundant_with]), 6),
                    }
                )
        corr_drop_set = set(dropped_correlated)
        selected = np.asarray([i for i in selected if i not in corr_drop_set], dtype=np.int64)

    stats = [
        {
            "feature": names[i],
            "mean": float(means[i]),
            "mode_sample": sampled_modes.get(names[i]),
            "std": float(std[i]),
            "nonzero_share": float(nonzero_share[i]),
            "selected": bool(i in set(selected.tolist())),
        }
        for i in range(X.shape[1])
    ]
    return {
        "method": "training-only variance and correlation analysis",
        "rows": int(X.shape[0]),
        "candidate_count": int(X.shape[1]),
        "selected_count": len(selected),
        "constant_features_dropped": [names[i] for i in constant_dropped],
        "correlation_threshold": float(correlation_threshold),
        "correlation_sample_rows": len(sample_rows),
        "correlation_features_analyzed": [names[i] for i in correlation_cols],
        "high_correlation_pairs_dropped": correlation_pairs,
        "selected_indices": selected.astype(int).tolist(),
        "selected_features": [names[i] for i in selected],
        "feature_statistics": stats,
        "describe_sample": descriptive,
        "mode_sample": sampled_modes,
    }
