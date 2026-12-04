"""Unit tests for CatBoost experiment runner and fold-local feature builders."""

import numpy as np
import pandas as pd

from airbnb_pricing.models.catboost_model import (
    evaluate_catboost_experiment,
    make_feature_builder,
    run_leakage_check,
)
from airbnb_pricing.splits import make_dev_holdout_split


def _make_synthetic_cb_df(n_hosts: int = 60, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    amenities_pool = [
        '["Wifi", "Kitchen", "Air conditioning"]',
        '["Wifi", "Pool", "Gym", "Elevator"]',
        '["Wifi", "Kitchen"]',
    ]
    for h in range(n_hosts):
        host_premium = float(rng.normal(0, 0.25))
        for _ in range(int(rng.integers(2, 5))):
            acc = int(rng.integers(1, 7))
            lat = float(rng.uniform(40.66, 40.80))
            lon = float(rng.uniform(-74.00, -73.92))
            am = str(rng.choice(amenities_pool))
            is_lux = 1.0 if "Pool" in am else 0.0
            log_p = 4.4 + 0.22 * acc + 0.35 * is_lux + host_premium + float(rng.normal(0, 0.2))
            rows.append(
                {
                    "host_id": h,
                    "price": float(np.expm1(log_p)),
                    "accommodates": float(acc),
                    "bedrooms": float(max(0, acc // 2)),
                    "beds": float(max(1, acc // 2)),
                    "bathrooms_num": 1.0,
                    "minimum_nights": 30.0,
                    "is_short_term": 0.0,
                    "availability_365": float(rng.integers(0, 366)),
                    "number_of_reviews": float(rng.integers(0, 100)),
                    "latitude": lat,
                    "longitude": lon,
                    "room_type": "Entire home/apt" if acc > 2 else "Private room",
                    "property_type": "Entire rental unit",
                    "neighbourhood_cleansed": "Midtown",
                    "neighbourhood_group_cleansed": "Manhattan",
                    "license_type": "missing",
                    "bath_privacy": "private",
                    "amenities": am,
                }
            )
    return pd.DataFrame(rows)


def test_catboost_experiment_and_artifacts():
    df = _make_synthetic_cb_df()
    dev_idx, ho_idx = make_dev_holdout_split(df)
    dev_df = df.iloc[dev_idx].reset_index(drop=True)
    ho_df = df.iloc[ho_idx].reset_index(drop=True)

    builder = make_feature_builder(
        use_geo=True,
        use_amenities=True,
        n_geo_clusters=5,
        amenities_top_k=10,
        amenities_min_freq=5,
    )
    res = evaluate_catboost_experiment(
        dev_df,
        ho_df,
        builder,
        max_iterations=80,
        early_stopping_rounds=20,
        return_artifacts=True,
    )

    assert res["cv"]["rmsle"]["mean"] > 0
    assert res["holdout"]["rmsle"] > 0
    assert len(res["best_iterations_cv"]) == 5
    assert 50 <= res["final_iterations"] <= 80
    assert len(res["artifacts"]["holdout_preds"]) == len(ho_df)
    assert len(res["artifacts"]["oof_preds"]) == len(dev_df)
    assert np.isfinite(res["artifacts"]["oof_preds"]).all()
    assert (res["artifacts"]["oof_preds"] >= 1.0).all()
    assert "geo_cluster" in res["artifacts"]["cat_cols"]
    assert "amenities_count" in res["artifacts"]["X_holdout"].columns


def test_feature_builder_is_fold_local_and_supports_extra_builders():
    df = _make_synthetic_cb_df()
    dev_idx, ho_idx = make_dev_holdout_split(df)
    tr_df = df.iloc[dev_idx]
    ev_df = df.iloc[ho_idx]

    ev_mutated = ev_df.copy()
    ev_mutated["latitude"] = 40.90
    ev_mutated["amenities"] = '["Helicopter Pad", "Private Island"]'

    def _extra_builder(train_frame: pd.DataFrame, eval_frame: pd.DataFrame):
        # Deliberately return a RangeIndex to verify index alignment safety
        tr_ex = pd.DataFrame({"extra_num": np.ones(len(train_frame)), "extra_cat": "a"})
        ev_ex = pd.DataFrame({"extra_num": np.zeros(len(eval_frame)), "extra_cat": "b"})
        return tr_ex, ev_ex, ["extra_cat"]

    builder = make_feature_builder(
        use_geo=True,
        use_amenities=True,
        n_geo_clusters=5,
        amenities_top_k=10,
        amenities_min_freq=5,
        extra_builders=[_extra_builder],
    )
    X_tr1, X_ev1, cats1 = builder(tr_df, ev_df)
    X_tr2, _, cats2 = builder(tr_df, ev_mutated)

    assert cats1 == cats2
    assert "extra_cat" in cats1
    assert len(X_tr1) == len(tr_df)
    assert len(X_ev1) == len(ev_df)
    pd.testing.assert_frame_equal(X_tr1, X_tr2)


def test_leakage_check_runs_and_returns_gap():
    df = _make_synthetic_cb_df()
    out = run_leakage_check(df, max_iterations=60, early_stopping_rounds=15)
    assert "stratified_group_kfold" in out
    assert "naive_kfold" in out
    assert "rmsle_optimism" in out["leakage_gap"]

    reused = run_leakage_check(
        df,
        max_iterations=60,
        early_stopping_rounds=15,
        precomputed_grouped=out["stratified_group_kfold"],
    )
    assert reused["stratified_group_kfold"] == out["stratified_group_kfold"]
