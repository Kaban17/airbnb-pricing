"""End-to-end pipeline and dense embedding feature extractor tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from airbnb_pricing.features.embeddings import (
    DenseEmbeddingFeatureExtractor,
    align_embeddings,
    load_embeddings_cache,
    make_embedding_feature_builder,
    save_embeddings_cache,
)
from airbnb_pricing.features.tfidf import make_tfidf_feature_builder
from airbnb_pricing.models.catboost_model import (
    evaluate_catboost_experiment,
    make_feature_builder,
    save_holdout_predictions,
)
from airbnb_pricing.splits import make_dev_holdout_split


def _make_synthetic_full_df(
    n_hosts: int = 50,
    emb_dim: int = 16,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rows = []
    emb_list = []
    amenities_pool = [
        '["Wifi", "Kitchen", "Air conditioning"]',
        '["Wifi", "Pool", "Gym", "Elevator"]',
        '["Wifi", "Kitchen"]',
    ]
    lid = 1000
    for h in range(n_hosts):
        is_lux = h % 2 == 0
        host_shift = float(rng.normal(0, 0.2))
        for j in range(3):
            lid += 1
            acc = int(rng.integers(3, 7) if is_lux else rng.integers(1, 3))
            lat = float(rng.uniform(40.70, 40.80))
            lon = float(rng.uniform(-74.00, -73.92))
            am = amenities_pool[1] if is_lux else amenities_pool[j % 2]
            text = (
                f"luxury penthouse skyline rooftop terrace doorman suite {j}"
                if is_lux
                else f"cozy private room shared bath quiet subway studio {j}"
            )
            log_p = 4.5 + 0.25 * acc + (0.6 if is_lux else 0.0) + host_shift + float(rng.normal(0, 0.15))
            rows.append(
                {
                    "id": lid,
                    "host_id": h,
                    "price": float(np.expm1(log_p)),
                    "accommodates": float(acc),
                    "bedrooms": float(max(0, acc // 2)),
                    "beds": float(max(1, acc // 2)),
                    "bathrooms_num": 1.0,
                    "minimum_nights": 30.0,
                    "is_short_term": 0.0,
                    "availability_365": float(rng.integers(0, 366)),
                    "number_of_reviews": float(rng.integers(0, 80)),
                    "latitude": lat,
                    "longitude": lon,
                    "room_type": "Entire home/apt" if is_lux else "Private room",
                    "property_type": "Entire rental unit",
                    "neighbourhood_cleansed": "Midtown",
                    "neighbourhood_group_cleansed": "Manhattan",
                    "license_type": "missing",
                    "bath_privacy": "private",
                    "amenities": am,
                    "text_full": text,
                    "name_clean": text[:30],
                    "description_len": float(len(text)),
                }
            )
            vec = rng.normal(0.5 if is_lux else -0.5, 0.5, size=emb_dim).astype(np.float32)
            vec /= np.linalg.norm(vec) + 1e-8
            emb_list.append(vec)

    df = pd.DataFrame(rows)
    ids = df["id"].to_numpy(dtype=np.int64)
    embeddings = np.vstack(emb_list)
    return df, ids, embeddings


def test_embeddings_cache_roundtrip_and_alignment(tmp_path):
    df, ids, embeddings = _make_synthetic_full_df(n_hosts=10, emb_dim=8)
    cache_path = tmp_path / "emb.npz"
    save_embeddings_cache(cache_path, ids, embeddings)
    loaded_ids, loaded_emb = load_embeddings_cache(cache_path)

    np.testing.assert_array_equal(loaded_ids, ids)
    np.testing.assert_allclose(loaded_emb, embeddings)

    reversed_df = df.iloc[::-1].reset_index(drop=True)
    aligned = align_embeddings(reversed_df, loaded_ids, loaded_emb)
    np.testing.assert_allclose(aligned, embeddings[::-1])

    missing_df = pd.DataFrame({"id": [99999999]})
    with pytest.raises(KeyError):
        align_embeddings(missing_df, loaded_ids, loaded_emb)


def test_dense_embedding_extractor_fold_local_and_no_host_leakage():
    df, ids, embeddings = _make_synthetic_full_df(n_hosts=40, emb_dim=12)
    train_df = df.iloc[:90].reset_index(drop=True)
    eval_df = df.iloc[90:].reset_index(drop=True)

    ext = DenseEmbeddingFeatureExtractor(
        ids=ids,
        embeddings=embeddings,
        n_pca_components=6,
        inner_splits=4,
    )
    X_tr1, X_ev1, cats = ext.fit_transform_pair(train_df, eval_df)
    assert cats == []
    assert list(X_tr1.columns) == ["emb_ridge_oof"] + [f"emb_pca_{i}" for i in range(6)]
    assert np.isfinite(X_tr1.to_numpy()).all()
    assert np.isfinite(X_ev1.to_numpy()).all()

    # Mutating eval_df prices must not affect X_train or X_eval
    eval_mut = eval_df.copy()
    eval_mut["price"] = 99999.0
    X_tr2, X_ev2, _ = ext.fit_transform_pair(train_df, eval_mut)
    pd.testing.assert_frame_equal(X_tr1, X_tr2)
    pd.testing.assert_frame_equal(X_ev1, X_ev2)

    # Zero-padding when n_pca_components > emb_dim keeps schema stable
    ext_pad = DenseEmbeddingFeatureExtractor(
        ids=ids,
        embeddings=embeddings,
        n_pca_components=16,
        inner_splits=4,
    )
    X_tr_pad, X_ev_pad, _ = ext_pad.fit_transform_pair(train_df, eval_df)
    assert len(X_tr_pad.columns) == 17
    assert (X_tr_pad[["emb_pca_12", "emb_pca_13", "emb_pca_14", "emb_pca_15"]].to_numpy() == 0.0).all()
    assert (X_ev_pad[["emb_pca_12", "emb_pca_13", "emb_pca_14", "emb_pca_15"]].to_numpy() == 0.0).all()

    # Perturbing host_id=0's prices slightly must not affect host_id=0's own OOF predictions
    perturbed = train_df.copy()
    host0_mask = perturbed["host_id"] == 0
    perturbed.loc[host0_mask, "price"] = perturbed.loc[host0_mask, "price"] * 1.001
    X_tr3, _, _ = ext.fit_transform_pair(perturbed, eval_df)
    np.testing.assert_allclose(
        X_tr1.loc[host0_mask, "emb_ridge_oof"].to_numpy(),
        X_tr3.loc[host0_mask, "emb_ridge_oof"].to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )


def test_full_end_to_end_pipeline_with_tfidf_and_embeddings(tmp_path):
    df, ids, embeddings = _make_synthetic_full_df(n_hosts=50, emb_dim=12)
    dev_idx, ho_idx = make_dev_holdout_split(df)
    dev_df = df.iloc[dev_idx].reset_index(drop=True)
    ho_df = df.iloc[ho_idx].reset_index(drop=True)

    builder = make_feature_builder(
        use_geo=True,
        use_amenities=True,
        n_geo_clusters=5,
        amenities_top_k=10,
        amenities_min_freq=5,
        extra_builders=[
            make_tfidf_feature_builder(max_features=200, min_df=2, n_svd_components=4, inner_splits=4),
            make_embedding_feature_builder(ids=ids, embeddings=embeddings, n_pca_components=4, inner_splits=4),
        ],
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
    X_ho = res["artifacts"]["X_holdout"]
    assert "tfidf_ridge_oof" in X_ho.columns
    assert "emb_ridge_oof" in X_ho.columns
    assert "emb_pca_0" in X_ho.columns

    pred_path = tmp_path / "holdout_predictions.parquet"
    save_holdout_predictions(
        ho_df,
        res["artifacts"]["holdout_preds"],
        model_name="catboost_geo_amenities_tfidf_dense",
        path=pred_path,
    )
    saved = pd.read_parquet(pred_path)
    assert len(saved) == len(ho_df)
    assert {"id", "price", "pred_price", "error", "abs_error", "log_error"}.issubset(saved.columns)
