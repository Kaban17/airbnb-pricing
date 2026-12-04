"""Unit tests for linear baselines and OLS diagnostics."""

import json

import numpy as np
import pandas as pd

from airbnb_pricing.metrics import merge_metrics_json
from airbnb_pricing.models.linear import (
    evaluate_linear_models,
    run_ols_diagnostics,
)
from airbnb_pricing.splits import make_dev_holdout_split


def _make_synthetic_listings(n_hosts: int = 80, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    room_types = ["Entire home/apt", "Private room", "Hotel room"]
    boroughs = ["Manhattan", "Brooklyn", "Queens"]
    for h in range(n_hosts):
        for _ in range(int(rng.integers(2, 5))):
            acc = int(rng.integers(1, 8))
            beds = max(1, acc // 2)
            bedrooms = max(0, beds - int(rng.integers(0, 2)))
            baths = float(rng.choice([1.0, 1.5, 2.0]))
            rt = str(rng.choice(room_types, p=[0.5, 0.4, 0.1]))
            borough = str(rng.choice(boroughs))
            is_short = float(rng.choice([0.0, 1.0]))
            log_p = (
                4.2
                + 0.25 * acc
                + (0.5 if rt == "Entire home/apt" else 0.0)
                + (0.9 if rt == "Hotel room" else 0.0)
                + (0.3 if borough == "Manhattan" else 0.0)
                + 0.3 * is_short
                + float(rng.normal(0, 0.25))
            )
            rows.append(
                {
                    "host_id": h,
                    "price": float(np.expm1(log_p)),
                    "accommodates": float(acc),
                    "bedrooms": float(bedrooms),
                    "beds": float(beds),
                    "bathrooms_num": baths,
                    "minimum_nights": float(rng.integers(1, 7)) if is_short else float(rng.integers(30, 90)),
                    "is_short_term": is_short,
                    "availability_365": float(rng.integers(0, 366)),
                    "number_of_reviews": float(rng.integers(0, 200)),
                    "reviews_per_month": float(rng.uniform(0.0, 5.0)),
                    "review_scores_rating": float(rng.uniform(4.0, 5.0)),
                    "has_reviews": float(rng.choice([0.0, 1.0], p=[0.25, 0.75])),
                    "host_is_superhost": float(rng.choice([0.0, 1.0])),
                    "calculated_host_listings_count": float(rng.integers(1, 10)),
                    "hosts_time_as_host_years": float(rng.uniform(0.5, 10.0)),
                    "latitude": float(rng.uniform(40.65, 40.82)),
                    "longitude": float(rng.uniform(-74.01, -73.90)),
                    "description_len": float(rng.integers(50, 800)),
                    "room_type": rt,
                    "property_type": "Entire rental unit",
                    "neighbourhood_cleansed": "Midtown" if borough == "Manhattan" else "Williamsburg",
                    "neighbourhood_group_cleansed": borough,
                    "license_type": "exempt" if rt == "Hotel room" else "missing",
                    "bath_privacy": "private",
                }
            )
    return pd.DataFrame(rows)


def test_ols_diagnostics_log1p_reduces_skewness():
    df = _make_synthetic_listings()
    diag = run_ols_diagnostics(df)
    assert diag["n_obs"] == len(df)
    assert diag["max_vif"] > 1.0
    assert abs(diag["ols_log1p"]["resid_skew"]) < abs(diag["ols_raw"]["resid_skew"])
    assert diag["ols_log1p"]["r_squared"] > 0.5
    assert "aic_jacobian_adjusted" in diag["ols_log1p"]


def test_evaluate_linear_models_handles_missing_and_unseen_categories():
    df = _make_synthetic_listings()
    dev_idx, ho_idx = make_dev_holdout_split(df)
    dev_df = df.iloc[dev_idx].reset_index(drop=True)
    ho_df = df.iloc[ho_idx].reset_index(drop=True)

    # Inject NaNs and an unseen holdout category to exercise imputers and OHE
    dev_df.loc[0:4, "review_scores_rating"] = np.nan
    ho_df.loc[0, "review_scores_rating"] = np.nan
    ho_df.loc[0, "neighbourhood_cleansed"] = "Unseen_Neighborhood"

    res = evaluate_linear_models(dev_df, ho_df, ridge_alphas=(1.0, 10.0), enet_alphas=(0.002,))
    for key in ("ols_raw", "ols_log1p", "ols_log1p_smearing", "ridge_log1p", "elasticnet_log1p"):
        assert key in res
        assert res[key]["cv"]["rmsle"]["mean"] > 0
        assert res[key]["holdout"]["rmsle"] > 0

    assert res["ols_log1p_smearing"]["smearing_cv_mean"] > 0.5
    assert res["ridge_log1p"]["cv"]["rmsle"]["mean"] < res["ols_log1p"]["cv"]["rmsle"]["mean"]
    assert res["ridge_log1p"]["cv"]["rmsle"]["mean"] < res["ols_raw"]["cv"]["rmsle"]["mean"]


def test_merge_metrics_json_preserves_existing_keys(tmp_path):
    path = tmp_path / "metrics.json"
    merge_metrics_json(path, {"a": 1})
    merge_metrics_json(path, {"b": 2})
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded == {"a": 1, "b": 2}
