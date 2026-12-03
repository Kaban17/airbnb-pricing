"""Data loading, target parsing, leakage removal, and domain-aware cleaning."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from airbnb_pricing.config import (
    DATA_RAW_PATH,
    DEFAULT_SCRAPE_DATE,
    EMPTY_OR_CONSTANT_COLUMNS,
    LEAKAGE_COLUMNS,
    MAX_NIGHTS_CLIP,
    NYC_BOUNDS,
    SCRAPER_AND_ID_COLUMNS,
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_NUM_PREFIX_RE = re.compile(r"(\d+(?:\.\d+)?)")


def parse_price(series: pd.Series) -> pd.Series:
    """Parse currency strings like '$1,250.00' into floats."""
    cleaned = series.astype(str).str.replace(r"[$,\s]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def parse_bathrooms_text(series: pd.Series) -> pd.DataFrame:
    """Parse Inside Airbnb `bathrooms_text` into numeric count and privacy type."""
    nums: list[float] = []
    privacies: list[str] = []

    for val in series:
        if pd.isna(val) or not str(val).strip():
            nums.append(np.nan)
            privacies.append("unspecified")
            continue

        text = str(val).strip().lower()
        if "half-bath" in text or "half bath" in text:
            num = 0.5
        else:
            match = _NUM_PREFIX_RE.search(text)
            num = float(match.group(1)) if match else np.nan

        if "shared" in text:
            privacy = "shared"
        elif "private" in text:
            privacy = "private"
        else:
            privacy = "unspecified"

        nums.append(num)
        privacies.append(privacy)

    return pd.DataFrame(
        {"bathrooms_num": nums, "bath_privacy": privacies},
        index=series.index,
    )


def extract_license_type(series: pd.Series) -> pd.Series:
    """Extract NYC Local Law 18 license category before dropping raw license IDs."""

    def _classify(val: object) -> str:
        if pd.isna(val):
            return "missing"
        text = str(val).strip()
        if not text:
            return "missing"
        upper = text.upper()
        if upper == "EXEMPT":
            return "exempt"
        if upper.startswith("OSE-STRREG"):
            return "ose_strreg"
        return "other"

    return series.map(_classify)


def clean_html_text(series: pd.Series) -> pd.Series:
    """Strip HTML tags, unescape entities, and normalize whitespace."""

    def _clean(val: object) -> str:
        if pd.isna(val):
            return ""
        text = html.unescape(str(val))
        text = _HTML_TAG_RE.sub(" ", text)
        text = _WHITESPACE_RE.sub(" ", text).strip()
        return text

    return series.map(_clean)


def parse_amenities_list(val: object) -> list[str]:
    """Safely parse the JSON-encoded `amenities` column into lowercase strings."""
    if pd.isna(val):
        return []
    text = str(val).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(item).strip().lower() for item in parsed if str(item).strip()]
    except (json.JSONDecodeError, TypeError):
        pass
    return []


def _parse_bool_flag(series: pd.Series) -> pd.Series:
    mapping = {"t": 1.0, "f": 0.0, "true": 1.0, "false": 0.0, True: 1.0, False: 0.0}
    return series.map(lambda v: mapping.get(v.lower() if isinstance(v, str) else v, np.nan))


def load_and_clean_listings(path: Path | str = DATA_RAW_PATH) -> pd.DataFrame:
    """Load Inside Airbnb listings, remove leakage columns, and apply deterministic cleaning.

    All operations here are strictly row-independent (no dataset-wide statistics are fitted),
    so running this step before train/test splitting introduces zero data leakage.
    """
    df = pd.read_csv(path, low_memory=False)

    # 1. Target parsing and validity filter
    df["price"] = parse_price(df["price"])
    valid_mask = (
        df["price"].notna()
        & (df["price"] > 0)
        & df["latitude"].between(NYC_BOUNDS["lat_min"], NYC_BOUNDS["lat_max"])
        & df["longitude"].between(NYC_BOUNDS["lon_min"], NYC_BOUNDS["lon_max"])
        & df["host_id"].notna()
    )
    df = df.loc[valid_mask].copy()

    # 2. Domain-specific row-wise parsing
    if "bathrooms_text" in df.columns:
        bath_df = parse_bathrooms_text(df["bathrooms_text"])
        df["bathrooms_num"] = bath_df["bathrooms_num"]
        df["bath_privacy"] = bath_df["bath_privacy"]
    else:
        df["bathrooms_num"] = np.nan
        df["bath_privacy"] = "unspecified"

    if "license" in df.columns:
        df["license_type"] = extract_license_type(df["license"])
    else:
        df["license_type"] = "missing"

    # 3. Clean text fields (name + description)
    clean_name = clean_html_text(df["name"]) if "name" in df.columns else pd.Series("", index=df.index)
    clean_desc = (
        clean_html_text(df["description"])
        if "description" in df.columns
        else pd.Series("", index=df.index)
    )
    df["name_clean"] = clean_name
    df["description_clean"] = clean_desc
    df["text_full"] = (clean_name + ". " + clean_desc).str.strip(". ")
    df["name_len"] = clean_name.str.len().astype(float)
    df["description_len"] = clean_desc.str.len().astype(float)
    df["has_description"] = (df["description_len"] > 0).astype(float)

    # 4. Clip extreme night limits (fixes INT32_MAX anomalies in maximum_nights*)
    for col in (
        "minimum_nights",
        "minimum_minimum_nights",
        "maximum_minimum_nights",
        "minimum_nights_avg_ntm",
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").clip(lower=1.0, upper=MAX_NIGHTS_CLIP)

    for col in (
        "maximum_nights",
        "minimum_maximum_nights",
        "maximum_maximum_nights",
        "maximum_nights_avg_ntm",
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").clip(lower=1.0, upper=MAX_NIGHTS_CLIP)

    df["is_short_term"] = np.where(
        df["minimum_nights"].notna(),
        (df["minimum_nights"] < 30).astype(float),
        np.nan,
    )

    # 5. Boolean host/availability flags
    for col in (
        "host_is_superhost",
        "host_has_profile_pic",
        "host_identity_verified",
        "has_availability",
    ):
        if col in df.columns:
            df[col] = _parse_bool_flag(df[col])

    # 6. Review recency relative to scrape date (row-independent, no leakage)
    if "last_scraped" in df.columns:
        scrape_dt = pd.to_datetime(df["last_scraped"], errors="coerce")
    else:
        scrape_dt = pd.Timestamp(DEFAULT_SCRAPE_DATE)

    for raw_col, out_col in (
        ("first_review", "days_since_first_review"),
        ("last_review", "days_since_last_review"),
    ):
        if raw_col in df.columns:
            review_dt = pd.to_datetime(df[raw_col], errors="coerce")
            df[out_col] = (scrape_dt - review_dt).dt.days.clip(lower=0).astype(float)
        else:
            df[out_col] = np.nan

    df["has_reviews"] = (pd.to_numeric(df["number_of_reviews"], errors="coerce").fillna(0) > 0).astype(
        float
    )

    # 7. Ensure amenities raw column exists for downstream fold-local parsing
    if "amenities" not in df.columns:
        df["amenities"] = "[]"

    # 8. Drop leakage, scraper metadata, raw sensitive/parsed columns, and empty/constant columns
    cols_to_drop = set(LEAKAGE_COLUMNS) | set(SCRAPER_AND_ID_COLUMNS) | set(EMPTY_OR_CONSTANT_COLUMNS)
    cols_to_drop |= {
        "license",
        "bathrooms_text",
        "first_review",
        "last_review",
        "name",
        "description",
        "host_about",
    }
    existing_drops = [c for c in cols_to_drop if c in df.columns]
    df = df.drop(columns=existing_drops)

    # 9. Normalize categorical columns as strings
    for cat_col in (
        "room_type",
        "property_type",
        "neighbourhood_cleansed",
        "neighbourhood_group_cleansed",
        "license_type",
        "bath_privacy",
    ):
        if cat_col in df.columns:
            df[cat_col] = df[cat_col].fillna("missing").astype(str)

    df["host_id"] = df["host_id"].astype(np.int64)
    if "id" in df.columns:
        df["id"] = df["id"].astype(np.int64)

    return df.reset_index(drop=True)
