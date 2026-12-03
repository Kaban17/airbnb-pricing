"""Base tabular numeric and categorical feature selection."""

from __future__ import annotations

import pandas as pd

from airbnb_pricing.config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    OLS_NUMERIC_FEATURES,
)


def get_available_columns(df: pd.DataFrame, candidates: tuple[str, ...]) -> list[str]:
    """Return candidate columns present in `df`, preserving order."""
    return [c for c in candidates if c in df.columns]


def extract_tabular_features(
    df: pd.DataFrame,
    include_categorical: bool = True,
    ols_subset: bool = False,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Select base numeric (and optionally categorical) columns without fitting any stats."""
    num_candidates = OLS_NUMERIC_FEATURES if ols_subset else NUMERIC_FEATURES
    num_cols = get_available_columns(df, num_candidates)
    cat_cols = get_available_columns(df, CATEGORICAL_FEATURES) if include_categorical else []

    out = pd.DataFrame(index=df.index)
    for col in num_cols:
        out[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    for col in cat_cols:
        out[col] = df[col].fillna("missing").astype(str)

    return out, num_cols, cat_cols
