"""Unit tests for tabular, geospatial, amenities, and TF-IDF feature extractors."""

import numpy as np
import pandas as pd
import pytest

from airbnb_pricing.features.amenities import AmenitiesFeatureExtractor
from airbnb_pricing.features.geo import GeoFeatureExtractor, haversine_km
from airbnb_pricing.features.tabular import extract_tabular_features
from airbnb_pricing.features.tfidf import TfidfFeatureExtractor, make_tfidf_feature_builder


def test_haversine_km_known_distance():
    # Times Square to Central Park is roughly 3.2 km
    dist = haversine_km(np.array([40.7580]), np.array([-73.9855]), 40.7829, -73.9654)[0]
    assert 3.0 < dist < 3.6


def test_geo_feature_extractor_requires_fit_and_outputs_km():
    df = pd.DataFrame(
        {
            "latitude": np.linspace(40.65, 40.80, 30),
            "longitude": np.linspace(-74.01, -73.90, 30),
        }
    )
    geo = GeoFeatureExtractor(n_clusters=3, random_state=42)
    with pytest.raises(RuntimeError):
        geo.transform(df)

    geo.fit(df)
    feats, num_cols, cat_cols = geo.transform(df)
    assert "geo_cluster_dist_km" in num_cols
    assert "dist_manhattan_min_km" in num_cols
    assert cat_cols == ["geo_cluster"]
    assert not feats[num_cols].isna().any().any()
    assert feats["geo_cluster_dist_km"].max() < 20.0


def test_amenities_feature_extractor_fold_local_and_requires_fit():
    train_df = pd.DataFrame(
        {
            "amenities": ['["Wifi", "Kitchen", "AC"]'] * 8
            + ['["Wifi", "Pool"]'] * 2,
        }
    )
    val_df = pd.DataFrame({"amenities": ['["Wifi", "Sauna", "Pool"]']})

    ext = AmenitiesFeatureExtractor(top_k=5, min_freq=2)
    with pytest.raises(RuntimeError):
        ext.transform(val_df)

    ext.fit(train_df)
    val_feats, num_cols, cat_cols = ext.transform(val_df)
    assert cat_cols == []
    assert "amenities_count" in num_cols
    assert val_feats["amenities_count"].iloc[0] == 3.0
    # "Wifi" is 100% in train (>98% max_freq) so excluded; "Sauna" unseen in train so excluded
    assert "amenity_wifi" not in val_feats.columns
    assert "amenity_sauna" not in val_feats.columns
    assert val_feats["amenity_pool"].iloc[0] == 1.0


def test_extract_tabular_features():
    df = pd.DataFrame(
        {
            "accommodates": [2, 4],
            "bedrooms": [1, 2],
            "room_type": ["Entire home/apt", None],
            "price": [150.0, 300.0],
        }
    )
    feats, num_cols, cat_cols = extract_tabular_features(df, include_categorical=True, ols_subset=True)
    assert num_cols == ["accommodates", "bedrooms"]
    assert cat_cols == ["room_type"]
    assert "price" not in feats.columns
    assert feats["room_type"].iloc[1] == "missing"


def _make_synthetic_text_df(n_hosts: int = 40, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    luxury_phrases = [
        "luxury penthouse rooftop manhattan view private terrace doorman",
        "modern loft soho panoramic skyline marble bath concierge",
    ]
    budget_phrases = [
        "cozy private room shared bath quiet brooklyn subway access",
        "simple studio queen bed clean basic kitchen convenient transit",
    ]
    rows = []
    for h in range(n_hosts):
        is_lux = h % 2 == 0
        for j in range(3):
            base_text = luxury_phrases[j % 2] if is_lux else budget_phrases[j % 2]
            price = float(rng.uniform(350, 600) if is_lux else rng.uniform(60, 120))
            rows.append(
                {
                    "host_id": h,
                    "price": price,
                    "text_full": f"{base_text} unit {j} bright spacious",
                }
            )
    return pd.DataFrame(rows)


def test_tfidf_feature_extractor_shapes_and_fold_locality():
    df = _make_synthetic_text_df(n_hosts=40)
    train_df = df.iloc[:90].reset_index(drop=True)
    eval_df = df.iloc[90:].reset_index(drop=True)

    builder = make_tfidf_feature_builder(
        max_features=500,
        min_df=2,
        n_svd_components=6,
        inner_splits=4,
    )
    X_tr1, X_ev1, cats1 = builder(train_df, eval_df)

    eval_mutated = eval_df.copy()
    eval_mutated["price"] = 9999.0
    eval_mutated["text_full"] = "totally unseen alien vocabulary xyzzy"
    X_tr2, _, cats2 = builder(train_df, eval_mutated)

    assert cats1 == [] and cats2 == []
    assert list(X_tr1.columns) == ["tfidf_ridge_oof"] + [f"tfidf_svd_{i}" for i in range(6)]
    assert list(X_ev1.columns) == list(X_tr1.columns)
    assert len(X_tr1) == len(train_df)
    assert len(X_ev1) == len(eval_df)
    assert np.isfinite(X_tr1.to_numpy()).all()
    assert np.isfinite(X_ev1.to_numpy()).all()
    # Fold-locality: eval_df mutations must not alter X_train at all
    pd.testing.assert_frame_equal(X_tr1, X_tr2)


def test_tfidf_nested_oof_has_no_host_target_leakage():
    df = _make_synthetic_text_df(n_hosts=40)
    train_df = df.iloc[:90].reset_index(drop=True)
    eval_df = df.iloc[90:].reset_index(drop=True)

    ext1 = TfidfFeatureExtractor(max_features=500, min_df=2, n_svd_components=4, inner_splits=4)
    X_tr1, _, _ = ext1.fit_transform_pair(train_df, eval_df)

    # Perturb host_id=0's prices slightly within the same quantile bin so split assignment is identical
    perturbed = train_df.copy()
    host0_mask = perturbed["host_id"] == 0
    perturbed.loc[host0_mask, "price"] = perturbed.loc[host0_mask, "price"] * 1.001

    ext2 = TfidfFeatureExtractor(max_features=500, min_df=2, n_svd_components=4, inner_splits=4)
    X_tr2, _, _ = ext2.fit_transform_pair(perturbed, eval_df)

    # Host 0's own OOF predictions must be strictly unaffected by its own target perturbation
    np.testing.assert_allclose(
        X_tr1.loc[host0_mask, "tfidf_ridge_oof"].to_numpy(),
        X_tr2.loc[host0_mask, "tfidf_ridge_oof"].to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )


def test_tfidf_handles_empty_missing_and_small_vocab_deterministically():
    df = _make_synthetic_text_df(n_hosts=30)
    train_df = df.iloc[:70].reset_index(drop=True)
    eval_df = df.iloc[70:].reset_index(drop=True)

    # 1. Missing text_full column -> safe fallback with stable schema
    train_no_text = train_df.drop(columns=["text_full"])
    eval_no_text = eval_df.drop(columns=["text_full"])
    ext_empty = TfidfFeatureExtractor(max_features=100, min_df=2, n_svd_components=4, inner_splits=3)
    X_tr_e, X_ev_e, _ = ext_empty.fit_transform_pair(train_no_text, eval_no_text)
    assert list(X_tr_e.columns) == ["tfidf_ridge_oof", "tfidf_svd_0", "tfidf_svd_1", "tfidf_svd_2", "tfidf_svd_3"]
    assert np.isfinite(X_tr_e.to_numpy()).all()
    assert np.isfinite(X_ev_e.to_numpy()).all()
    assert (X_tr_e[["tfidf_svd_0", "tfidf_svd_1", "tfidf_svd_2", "tfidf_svd_3"]].to_numpy() == 0.0).all()

    # 2. Small vocabulary (< n_svd_components) -> padded to stable schema and deterministic
    train_tiny = train_df.copy()
    eval_tiny = eval_df.copy()
    train_tiny["text_full"] = ["alpha beta" if i % 2 == 0 else "alpha" for i in range(len(train_tiny))]
    eval_tiny["text_full"] = ["alpha beta"] * len(eval_tiny)

    builder = make_tfidf_feature_builder(max_features=10, min_df=2, n_svd_components=4, inner_splits=3)
    X_tr1, X_ev1, _ = builder(train_tiny, eval_tiny)
    X_tr2, X_ev2, _ = builder(train_tiny, eval_tiny)

    assert list(X_tr1.columns) == ["tfidf_ridge_oof", "tfidf_svd_0", "tfidf_svd_1", "tfidf_svd_2", "tfidf_svd_3"]
    pd.testing.assert_frame_equal(X_tr1, X_tr2)
    pd.testing.assert_frame_equal(X_ev1, X_ev2)
