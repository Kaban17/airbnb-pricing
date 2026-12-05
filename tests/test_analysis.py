"""Unit tests for segmented error analysis and native CatBoost TreeSHAP."""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from airbnb_pricing.analysis.error_analysis import compute_error_analysis
from airbnb_pricing.analysis.shap_analysis import (
    compute_catboost_shap_values,
    summarize_shap_importance,
)


def test_compute_error_analysis_segments_and_top_errors():
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "price": [80.0, 150.0, 350.0, 750.0, 1500.0, 3000.0],
            "pred_price": [90.0, 140.0, 320.0, 600.0, 1100.0, 1200.0],
            "neighbourhood_group_cleansed": [
                "Brooklyn",
                "Manhattan",
                "Manhattan",
                "Manhattan",
                "Manhattan",
                "Manhattan",
            ],
            "room_type": [
                "Private room",
                "Entire home/apt",
                "Entire home/apt",
                "Entire home/apt",
                "Entire home/apt",
                "Entire home/apt",
            ],
            "description_len": [50.0, 200.0, 300.0, 80.0, 400.0, 500.0],
            "model_name": ["catboost_geo_amenities_tfidf"] * 6,
        }
    )
    out = compute_error_analysis(df)
    assert out["model_name"] == "catboost_geo_amenities_tfidf"
    assert out["overall"]["count"] == 6
    assert len(out["by_price_segment"]) == 6
    assert out["by_price_segment"][-1]["segment"] == ">$2000"
    assert out["by_price_segment"][-1]["mean_log_bias"] < 0
    assert len(out["by_description_length"]) == 2
    # Worst absolute error is listing id=6 ($3000 vs $1200)
    assert out["top_10_abs_errors"][0]["id"] == 6


def test_catboost_shap_additivity_and_summary():
    rng = np.random.default_rng(42)
    n = 60
    X = pd.DataFrame(
        {
            "accommodates": rng.integers(1, 7, size=n).astype(float),
            "dist_km": rng.uniform(0.5, 15.0, size=n),
            "room_type": rng.choice(["Entire home/apt", "Private room"], size=n),
        }
    )
    y = 4.5 + 0.25 * X["accommodates"] - 0.05 * X["dist_km"] + np.where(
        X["room_type"] == "Entire home/apt", 0.4, 0.0
    )
    pool = Pool(X, y, cat_features=["room_type"])
    model = CatBoostRegressor(
        iterations=40,
        depth=4,
        learning_rate=0.1,
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(pool)

    shap_vals, expected = compute_catboost_shap_values(model, X, ["room_type"])
    preds = model.predict(pool)

    assert shap_vals.shape == (n, 3)
    np.testing.assert_allclose(shap_vals.sum(axis=1) + expected, preds, rtol=1e-5, atol=1e-5)

    summary = summarize_shap_importance(shap_vals, list(X.columns), top_k=3)
    assert len(summary) == 3
    assert summary[0]["mean_abs_shap"] >= summary[1]["mean_abs_shap"] >= summary[2]["mean_abs_shap"]
