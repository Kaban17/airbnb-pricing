"""Leakage-free stratified group splitting by host_id and log-price quantiles."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedGroupKFold

from airbnb_pricing.config import N_SPLITS, PRICE_QUANTILE_BINS, RANDOM_STATE


def make_price_bins(
    y: pd.Series | np.ndarray,
    n_bins: int = PRICE_QUANTILE_BINS,
) -> np.ndarray:
    """Create quantile bins of log1p(price) for stratified group splitting."""
    y_log = np.log1p(np.asarray(y, dtype=float))
    bins = pd.qcut(y_log, q=n_bins, labels=False, duplicates="drop")
    return np.asarray(bins, dtype=int)


def make_dev_holdout_split(
    df: pd.DataFrame,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
    group_col: str = "host_id",
    target_col: str = "price",
) -> tuple[np.ndarray, np.ndarray]:
    """Split dataset into 80% dev and 20% holdout with zero host_id overlap."""
    bins = make_price_bins(df[target_col])
    groups = df[group_col].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    dev_idx, holdout_idx = next(sgkf.split(df, bins, groups))
    return dev_idx, holdout_idx


def iter_cv_splits(
    df: pd.DataFrame,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
    group_col: str = "host_id",
    target_col: str = "price",
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return deterministic StratifiedGroupKFold (train_idx, val_idx) pairs."""
    bins = make_price_bins(df[target_col])
    groups = df[group_col].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(sgkf.split(df, bins, groups))


def iter_naive_kfold_splits(
    df: pd.DataFrame,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Naive KFold without host grouping — used only to quantify host_id leakage."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(kf.split(df))
