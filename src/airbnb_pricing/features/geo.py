"""Geospatial features: Haversine landmark distances and fold-local KMeans clusters."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from airbnb_pricing.config import NYC_LANDMARKS, RANDOM_STATE

EARTH_RADIUS_KM = 6371.0088
NYC_REF_LAT_DEG = 40.71
KM_PER_DEG_LAT = 111.132
KM_PER_DEG_LON_NYC = 111.320 * float(np.cos(np.radians(NYC_REF_LAT_DEG)))


def _project_nyc_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Project NYC lat/lon into isotropic local kilometer coordinates for clustering."""
    return np.column_stack([lat * KM_PER_DEG_LAT, lon * KM_PER_DEG_LON_NYC])


def haversine_km(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: float,
    lon2: float,
) -> np.ndarray:
    """Vectorized Haversine distance in kilometers."""
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


class GeoFeatureExtractor:
    """Fold-local geospatial feature generator."""

    def __init__(self, n_clusters: int = 20, random_state: int = RANDOM_STATE) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state
        self._kmeans: KMeans | None = None

    def fit(self, df: pd.DataFrame) -> GeoFeatureExtractor:
        lat = df["latitude"].to_numpy(dtype=float)
        lon = df["longitude"].to_numpy(dtype=float)
        coords_km = _project_nyc_km(lat, lon)
        k = min(self.n_clusters, len(coords_km), max(1, len(coords_km) // 10))
        self._kmeans = KMeans(n_clusters=k, n_init=10, random_state=self.random_state)
        self._kmeans.fit(coords_km)
        return self

    def transform(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
        if self._kmeans is None:
            raise RuntimeError("GeoFeatureExtractor must be fitted before transform.")

        lat = df["latitude"].to_numpy(dtype=float)
        lon = df["longitude"].to_numpy(dtype=float)
        coords_km = _project_nyc_km(lat, lon)

        out: dict[str, np.ndarray | pd.Series] = {}
        manhattan_dists = []
        for name, (lm_lat, lm_lon) in NYC_LANDMARKS.items():
            dist = haversine_km(lat, lon, lm_lat, lm_lon)
            out[f"dist_{name}_km"] = dist
            if name in ("times_square", "central_park", "wall_street"):
                manhattan_dists.append(dist)

        out["dist_manhattan_min_km"] = np.min(np.vstack(manhattan_dists), axis=0)

        # Distance in km to nearest cluster center + cluster ID as categorical feature
        cluster_dists_km = self._kmeans.transform(coords_km)
        out["geo_cluster_dist_km"] = np.min(cluster_dists_km, axis=1)
        cluster_ids = self._kmeans.predict(coords_km)
        out["geo_cluster"] = pd.Series(cluster_ids, index=df.index).map(lambda c: f"cluster_{c}")

        num_cols = [k for k in out if k != "geo_cluster"]
        cat_cols = ["geo_cluster"]
        return pd.DataFrame(out, index=df.index), num_cols, cat_cols
