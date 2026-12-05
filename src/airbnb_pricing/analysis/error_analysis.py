"""Segmented holdout error analysis across price bands, boroughs, room types, and text length."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from airbnb_pricing.config import RESULTS_DIR
from airbnb_pricing.metrics import evaluate_predictions

PRICE_BINS = [0.0, 100.0, 250.0, 500.0, 1000.0, 2000.0, float("inf")]
PRICE_LABELS = ["<$100", "$100-250", "$250-500", "$500-1000", "$1000-2000", ">$2000"]


def _summarize_group(df: pd.DataFrame) -> dict[str, Any]:
    y_true = df["price"].to_numpy(dtype=float)
    y_pred = df["pred_price"].to_numpy(dtype=float)
    metrics = evaluate_predictions(y_true, y_pred)
    log_err = np.log1p(y_pred) - np.log1p(y_true)
    return {
        "count": len(df),
        "mean_price": float(np.mean(y_true)),
        "median_price": float(np.median(y_true)),
        "rmsle": float(metrics["rmsle"]),
        "mae": float(metrics["mae"]),
        "mape": float(metrics["mape"]),
        "rmse": float(metrics["rmse"]),
        "mean_log_bias": float(np.mean(log_err)),
    }


def _breakdown_by_column(df: pd.DataFrame, col: str, order: list[str] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if order is not None:
        keys = [k for k in order if (df[col] == k).any()]
    else:
        keys = df[col].value_counts().index.tolist()

    for key in keys:
        sub = df.loc[df[col] == key]
        if len(sub) == 0:
            continue
        entry = {"segment": str(key)}
        entry.update(_summarize_group(sub))
        rows.append(entry)
    return rows


def _top_errors(df: pd.DataFrame, sort_col: str, n: int = 10) -> list[dict[str, Any]]:
    cols = [
        c
        for c in (
            "id",
            "price",
            "pred_price",
            "error",
            "abs_error",
            "log_error",
            "neighbourhood_group_cleansed",
            "neighbourhood_cleansed",
            "room_type",
            "accommodates",
            "name_clean",
        )
        if c in df.columns
    ]
    top = df.assign(_abs_sort=np.abs(df[sort_col])).sort_values("_abs_sort", ascending=False).head(n)
    records: list[dict[str, Any]] = []
    for _, row in top[cols].iterrows():
        rec: dict[str, Any] = {}
        for c in cols:
            val = row[c]
            if pd.isna(val):
                rec[c] = None
            elif isinstance(val, (np.integer, int)):
                rec[c] = int(val)
            elif isinstance(val, (np.floating, float)):
                rec[c] = round(float(val), 4)
            else:
                rec[c] = str(val)
        records.append(rec)
    return records


def compute_error_analysis(pred_df: pd.DataFrame) -> dict[str, Any]:
    """Compute segmented error breakdown and worst-error tables from holdout predictions."""
    df = pred_df.copy()
    if "error" not in df.columns:
        df["error"] = df["pred_price"] - df["price"]
    if "abs_error" not in df.columns:
        df["abs_error"] = np.abs(df["error"])
    if "log_error" not in df.columns:
        df["log_error"] = np.log1p(df["pred_price"]) - np.log1p(df["price"])

    df["price_segment"] = pd.cut(
        df["price"],
        bins=PRICE_BINS,
        labels=PRICE_LABELS,
        right=False,
    ).astype(str)

    if "description_len" in df.columns:
        df["description_bucket"] = np.where(
            df["description_len"].fillna(0) < 100.0,
            "<100 chars",
            ">=100 chars",
        )
    else:
        df["description_bucket"] = "unknown"

    model_name = (
        str(df["model_name"].iloc[0])
        if "model_name" in df.columns and len(df) > 0
        else "unknown"
    )

    result: dict[str, Any] = {
        "model_name": model_name,
        "overall": _summarize_group(df),
        "by_price_segment": _breakdown_by_column(df, "price_segment", order=PRICE_LABELS),
        "by_borough": (
            _breakdown_by_column(df, "neighbourhood_group_cleansed")
            if "neighbourhood_group_cleansed" in df.columns
            else []
        ),
        "by_room_type": (
            _breakdown_by_column(df, "room_type")
            if "room_type" in df.columns
            else []
        ),
        "by_description_length": _breakdown_by_column(
            df,
            "description_bucket",
            order=["<100 chars", ">=100 chars"],
        ),
        "top_10_abs_errors": _top_errors(df, "abs_error", n=10),
        "top_10_log_errors": _top_errors(df, "log_error", n=10),
    }
    return result


def save_error_analysis(
    pred_path: Path = RESULTS_DIR / "holdout_predictions.parquet",
    output_path: Path = RESULTS_DIR / "error_analysis.json",
) -> dict[str, Any]:
    """Load holdout predictions, compute error breakdown, and save JSON."""
    pred_df = pd.read_parquet(pred_path)
    analysis = compute_error_analysis(pred_df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    return analysis
