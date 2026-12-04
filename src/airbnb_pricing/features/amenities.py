"""Fold-local amenities feature extractor (count + top-K binary indicators)."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd

from airbnb_pricing.data import parse_amenities_list

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(text: str) -> str:
    return _SLUG_RE.sub("_", text.lower()).strip("_")[:40]


class AmenitiesFeatureExtractor:
    """Extract amenity counts and fold-local top-K binary indicators."""

    def __init__(self, top_k: int = 60, min_freq: int = 20) -> None:
        self.top_k = top_k
        self.min_freq = min_freq
        self._selected: list[tuple[str, str]] | None = None

    def fit(self, df: pd.DataFrame) -> AmenitiesFeatureExtractor:
        counts: Counter[str] = Counter()
        for raw in df["amenities"]:
            for item in set(parse_amenities_list(raw)):
                counts[item] += 1

        # Keep amenities that are neither ultra-rare nor near-100% constant (deterministic tie-break)
        max_freq = int(len(df) * 0.98)
        candidates = sorted(
            (
                (item, freq)
                for item, freq in counts.items()
                if self.min_freq <= freq <= max_freq
            ),
            key=lambda kv: (-kv[1], kv[0]),
        )[: self.top_k]

        used_names: set[str] = set()
        self._selected = []
        for item, _ in candidates:
            col = f"amenity_{_slugify(item)}"
            while col in used_names:
                col += "_x"
            used_names.add(col)
            self._selected.append((item, col))
        return self

    def transform(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
        if self._selected is None:
            raise RuntimeError("AmenitiesFeatureExtractor must be fitted before transform.")

        parsed = [set(parse_amenities_list(raw)) for raw in df["amenities"]]
        n = len(parsed)

        data: dict[str, np.ndarray] = {
            "amenities_count": np.array([len(s) for s in parsed], dtype=float),
        }
        for item, col in self._selected:
            data[col] = np.fromiter((1.0 if item in s else 0.0 for s in parsed), dtype=float, count=n)

        out = pd.DataFrame(data, index=df.index)
        return out, list(out.columns), []
