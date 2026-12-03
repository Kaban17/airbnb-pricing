"""Unit tests verifying zero host_id leakage across dev/holdout and CV splits."""

import numpy as np
import pandas as pd

from airbnb_pricing.splits import iter_cv_splits, make_dev_holdout_split


def _make_synthetic_df(n_hosts: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for h in range(n_hosts):
        n_listings = int(rng.integers(1, 6))
        base_price = float(np.exp(rng.normal(5.2, 0.7)))
        for _ in range(n_listings):
            rows.append(
                {
                    "host_id": h,
                    "price": max(20.0, base_price * float(rng.uniform(0.85, 1.15))),
                }
            )
    return pd.DataFrame(rows)


def test_dev_holdout_has_zero_host_overlap():
    df = _make_synthetic_df()
    dev_idx, holdout_idx = make_dev_holdout_split(df)

    dev_hosts = set(df.iloc[dev_idx]["host_id"])
    holdout_hosts = set(df.iloc[holdout_idx]["host_id"])

    assert len(dev_hosts & holdout_hosts) == 0
    assert len(dev_idx) + len(holdout_idx) == len(df)
    assert 0.15 <= len(holdout_idx) / len(df) <= 0.25


def test_cv_splits_have_zero_host_overlap_and_cover_all_rows():
    df = _make_synthetic_df()
    dev_idx, _ = make_dev_holdout_split(df)
    dev_df = df.iloc[dev_idx].reset_index(drop=True)

    splits = iter_cv_splits(dev_df, n_splits=5)
    assert len(splits) == 5

    seen_val = []
    for tr_idx, va_idx in splits:
        tr_hosts = set(dev_df.iloc[tr_idx]["host_id"])
        va_hosts = set(dev_df.iloc[va_idx]["host_id"])
        assert len(tr_hosts & va_hosts) == 0
        seen_val.extend(va_idx.tolist())

    assert sorted(seen_val) == list(range(len(dev_df)))
