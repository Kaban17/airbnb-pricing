"""Unit tests for tabular, geospatial, and amenities feature extractors."""

import numpy as np
import pandas as pd
import pytest

from airbnb_pricing.features.amenities import AmenitiesFeatureExtractor
from airbnb_pricing.features.geo import GeoFeatureExtractor, haversine_km
from airbnb_pricing.features.tabular import extract_tabular_features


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
