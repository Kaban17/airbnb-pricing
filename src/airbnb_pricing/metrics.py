"""Regression metrics and safe log1p inverse transforms."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from airbnb_pricing.config import MAX_PRED_PRICE, P99_PRICE_THRESHOLD


def safe_expm1(
    y_pred_log: np.ndarray,
    max_price: float = MAX_PRED_PRICE,
    smearing: float = 1.0,
) -> np.ndarray:
    """Safely invert log1p predictions to dollars with overflow protection.

    For z = log(1 + y), Duan's smearing inverse is exp(z_hat) * smearing - 1.
    When smearing == 1.0, this reduces to expm1(z_hat).
    """
    clipped = np.clip(np.asarray(y_pred_log, dtype=float), 0.0, np.log1p(max_price))
    preds = np.exp(clipped) * smearing - 1.0
    return np.clip(preds, 1.0, max_price)


def compute_duan_smearing(y_train_log: np.ndarray, y_train_pred_log: np.ndarray) -> float:
    """Compute Duan's nonparametric smearing estimator strictly on train residuals."""
    resid = np.clip(
        np.asarray(y_train_log, dtype=float) - np.asarray(y_train_pred_log, dtype=float),
        -10.0,
        10.0,
    )
    return float(np.mean(np.exp(resid)))


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    p99_threshold: float = P99_PRICE_THRESHOLD,
) -> dict[str, float]:
    """Compute primary and p99-segment regression metrics in dollar and log space."""
    yt = np.asarray(y_true, dtype=float)
    if np.any(yt <= 0):
        raise ValueError("y_true must contain strictly positive prices.")
    yp = np.clip(np.asarray(y_pred, dtype=float), 1.0, None)

    err = yp - yt
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    mape = float(np.mean(np.abs(err) / yt) * 100.0)
    rmsle = float(np.sqrt(np.mean((np.log1p(yp) - np.log1p(yt)) ** 2)))

    mask_p99 = yt <= p99_threshold
    if np.any(mask_p99):
        err_p99 = err[mask_p99]
        rmse_p99 = float(np.sqrt(np.mean(err_p99**2)))
        mae_p99 = float(np.mean(np.abs(err_p99)))
    else:
        rmse_p99 = float("nan")
        mae_p99 = float("nan")

    return {
        "rmsle": rmsle,
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
        "rmse_p99": rmse_p99,
        "mae_p99": mae_p99,
    }


def aggregate_cv_metrics(fold_metrics: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Aggregate fold-level metric dicts into mean and std."""
    if not fold_metrics:
        raise ValueError("fold_metrics must not be empty.")
    keys = list(fold_metrics[0].keys())
    return {
        key: {
            "mean": float(np.mean([m[key] for m in fold_metrics])),
            "std": float(np.std([m[key] for m in fold_metrics], ddof=0)),
        }
        for key in keys
    }


def merge_metrics_json(path: Path, updates: dict[str, Any]) -> None:
    """Merge experiment metric updates into a JSON file while preserving existing keys."""
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
    existing.update(updates)
    path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
