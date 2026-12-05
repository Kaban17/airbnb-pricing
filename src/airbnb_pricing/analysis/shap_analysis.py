"""Native CatBoost TreeSHAP computation for the CV-selected best model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from airbnb_pricing.config import (
    DATA_RAW_PATH,
    EMBEDDING_CACHE_PATH,
    RESULTS_DIR,
)
from airbnb_pricing.data import load_and_clean_listings
from airbnb_pricing.features.embeddings import (
    extract_or_load_embeddings,
    make_embedding_feature_builder,
)
from airbnb_pricing.features.tfidf import make_tfidf_feature_builder
from airbnb_pricing.models.catboost_model import (
    DEFAULT_CB_PARAMS,
    FeatureBuilder,
    make_feature_builder,
)
from airbnb_pricing.splits import make_dev_holdout_split


def _build_registered_feature_builder(
    model_name: str,
    df: pd.DataFrame,
    cache_path: Path = EMBEDDING_CACHE_PATH,
) -> FeatureBuilder:
    if model_name == "catboost_tabular":
        return make_feature_builder(use_geo=False, use_amenities=False)
    if model_name == "catboost_geo_amenities":
        return make_feature_builder(use_geo=True, use_amenities=True)
    if model_name == "catboost_geo_amenities_tfidf":
        return make_feature_builder(
            use_geo=True,
            use_amenities=True,
            extra_builders=[make_tfidf_feature_builder()],
        )
    if model_name == "catboost_geo_amenities_dense":
        ids, embeddings = extract_or_load_embeddings(df, cache_path=cache_path)
        return make_feature_builder(
            use_geo=True,
            use_amenities=True,
            extra_builders=[make_embedding_feature_builder(ids=ids, embeddings=embeddings)],
        )
    if model_name == "catboost_geo_amenities_tfidf_dense":
        ids, embeddings = extract_or_load_embeddings(df, cache_path=cache_path)
        return make_feature_builder(
            use_geo=True,
            use_amenities=True,
            extra_builders=[
                make_tfidf_feature_builder(),
                make_embedding_feature_builder(ids=ids, embeddings=embeddings),
            ],
        )
    raise ValueError(f"Unsupported CatBoost model_name for SHAP analysis: {model_name}")


def compute_catboost_shap_values(
    model: CatBoostRegressor,
    X_eval: pd.DataFrame,
    cat_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact native CatBoost TreeSHAP values and expected values."""
    eval_pool = Pool(X_eval, cat_features=cat_cols)
    raw_shap = np.asarray(
        model.get_feature_importance(eval_pool, type="ShapValues"),
        dtype=float,
    )
    shap_values = raw_shap[:, :-1]
    expected_values = raw_shap[:, -1]
    return shap_values, expected_values


def summarize_shap_importance(
    shap_values: np.ndarray,
    feature_names: list[str],
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Rank features by mean absolute SHAP value in log1p(price) units."""
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    order = np.argsort(mean_abs)[::-1][:top_k]
    summary: list[dict[str, Any]] = []
    for idx in order:
        val = float(mean_abs[idx])
        summary.append(
            {
                "feature": feature_names[int(idx)],
                "mean_abs_shap": round(val, 6),
                "approx_pct_impact": round(float(np.expm1(val) * 100.0), 2),
            }
        )
    return summary


def run_holdout_shap_analysis(
    data_path: Path = DATA_RAW_PATH,
    results_dir: Path = RESULTS_DIR,
    cache_path: Path = EMBEDDING_CACHE_PATH,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Refit the CV-selected winning CatBoost model on dev and compute exact holdout TreeSHAP."""
    metrics_path = results_dir / "metrics.json"
    all_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    if model_name is None:
        pred_path = results_dir / "holdout_predictions.parquet"
        if pred_path.exists():
            pred_df = pd.read_parquet(pred_path, columns=["model_name"])
            model_name = str(pred_df["model_name"].iloc[0])
        else:
            cb_candidates = {
                k: v["cv"]["rmsle"]["mean"]
                for k, v in all_metrics.items()
                if k.startswith("catboost_") and "cv" in v
            }
            model_name = min(cb_candidates, key=cb_candidates.__getitem__)

    final_iterations = int(all_metrics[model_name]["final_iterations"])

    df = load_and_clean_listings(data_path)
    dev_idx, ho_idx = make_dev_holdout_split(df)
    dev_df = df.iloc[dev_idx].reset_index(drop=True)
    holdout_df = df.iloc[ho_idx].reset_index(drop=True)

    builder = _build_registered_feature_builder(model_name, df, cache_path=cache_path)
    X_dev, X_ho, cat_cols = builder(dev_df, holdout_df)

    y_dev_log = np.log1p(dev_df["price"].to_numpy(dtype=float))
    dev_pool = Pool(X_dev, y_dev_log, cat_features=cat_cols)

    params = dict(DEFAULT_CB_PARAMS)
    params.pop("iterations", None)
    model = CatBoostRegressor(iterations=final_iterations, **params)
    model.fit(dev_pool)

    shap_values, expected_values = compute_catboost_shap_values(model, X_ho, cat_cols)
    top_features = summarize_shap_importance(shap_values, list(X_ho.columns), top_k=20)

    return {
        "model_name": model_name,
        "final_iterations": final_iterations,
        "shap_values": shap_values,
        "expected_values": expected_values,
        "X_holdout": X_ho,
        "cat_cols": cat_cols,
        "top_features": top_features,
        "dev_df": dev_df,
        "holdout_df": holdout_df,
    }
