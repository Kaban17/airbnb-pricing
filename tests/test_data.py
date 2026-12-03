"""Unit tests for data parsing, cleaning, and leakage removal."""

import numpy as np
import pandas as pd

from airbnb_pricing.config import (
    EMPTY_OR_CONSTANT_COLUMNS,
    LEAKAGE_COLUMNS,
    MAX_NIGHTS_CLIP,
    SCRAPER_AND_ID_COLUMNS,
)
from airbnb_pricing.data import (
    clean_html_text,
    extract_license_type,
    load_and_clean_listings,
    parse_amenities_list,
    parse_bathrooms_text,
    parse_price,
)


def test_parse_price():
    s = pd.Series(["$182.46", "$1,250.00 ", "", None, "invalid"])
    out = parse_price(s)
    assert np.isclose(out.iloc[0], 182.46)
    assert np.isclose(out.iloc[1], 1250.0)
    assert pd.isna(out.iloc[2])
    assert pd.isna(out.iloc[3])
    assert pd.isna(out.iloc[4])


def test_parse_bathrooms_text():
    s = pd.Series(
        [
            "1 bath",
            "1.5 shared baths",
            "2 private baths",
            "Half-bath",
            "Shared half-bath",
            "Private half-bath",
            "0 shared baths",
            None,
        ]
    )
    out = parse_bathrooms_text(s)
    assert out["bathrooms_num"].iloc[0] == 1.0
    assert out["bath_privacy"].iloc[0] == "unspecified"
    assert out["bathrooms_num"].iloc[1] == 1.5
    assert out["bath_privacy"].iloc[1] == "shared"
    assert out["bathrooms_num"].iloc[2] == 2.0
    assert out["bath_privacy"].iloc[2] == "private"
    assert out["bathrooms_num"].iloc[3] == 0.5
    assert out["bathrooms_num"].iloc[4] == 0.5
    assert out["bath_privacy"].iloc[4] == "shared"
    assert out["bathrooms_num"].iloc[5] == 0.5
    assert out["bath_privacy"].iloc[5] == "private"
    assert out["bathrooms_num"].iloc[6] == 0.0
    assert pd.isna(out["bathrooms_num"].iloc[7])


def test_extract_license_type():
    s = pd.Series(["Exempt", "OSE-STRREG-0001234", "other-123", "", None])
    out = extract_license_type(s)
    assert list(out) == ["exempt", "ose_strreg", "other", "missing", "missing"]


def test_clean_html_text():
    s = pd.Series(["Hello<br /><br />World &amp; NYC!  ", None])
    out = clean_html_text(s)
    assert out.iloc[0] == "Hello World & NYC!"
    assert out.iloc[1] == ""


def test_parse_amenities_list():
    assert parse_amenities_list('["Wifi", " Kitchen ", "AC"]') == ["wifi", "kitchen", "ac"]
    assert parse_amenities_list("not json") == []
    assert parse_amenities_list(None) == []


def test_load_and_clean_removes_leakage_and_clips_nights(tmp_path):
    csv_path = tmp_path / "mini.csv"
    df_raw = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "host_id": [100, 101, 102],
            "price": ["$200.00", "", "$500.00"],
            "price_quote_price_per_night": [200.0, 150.0, 500.0],
            "estimated_revenue_l365d": [10000.0, 0.0, 20000.0],
            "source": ["", "previous scrape", "previous scrape"],
            "latitude": [40.75, 40.76, 40.71],
            "longitude": [-73.98, -73.99, -73.95],
            "bathrooms_text": ["1.5 baths", "1 bath", "Shared half-bath"],
            "license": ["Exempt", None, "OSE-STRREG-99"],
            "name": ["Cozy Apt", "Missing Price", "Luxury Loft"],
            "description": ["Great<br/>place", "Ignored", "Near park"],
            "minimum_nights": [30, 30, 2],
            "maximum_nights": [2147483647, 365, 90],
            "number_of_reviews": [10, 0, 0],
            "last_scraped": ["2026-09-14", "2026-09-14", "2026-09-14"],
            "first_review": ["2025-09-14", None, None],
            "last_review": ["2026-09-01", None, None],
            "room_type": ["Entire home/apt", "Private room", "Entire home/apt"],
            "property_type": ["Entire rental unit", "Private room", "Entire loft"],
            "neighbourhood_cleansed": ["Midtown", "Harlem", "SoHo"],
            "neighbourhood_group_cleansed": ["Manhattan", "Manhattan", "Manhattan"],
            "amenities": ['["Wifi", "AC"]', "[]", '["Wifi"]'],
        }
    )
    df_raw.to_csv(csv_path, index=False)

    cleaned = load_and_clean_listings(csv_path)
    assert len(cleaned) == 2
    for col in LEAKAGE_COLUMNS + SCRAPER_AND_ID_COLUMNS + EMPTY_OR_CONSTANT_COLUMNS:
        assert col not in cleaned.columns
    assert "license" not in cleaned.columns
    assert list(cleaned["license_type"]) == ["exempt", "ose_strreg"]
    assert cleaned["maximum_nights"].max() <= MAX_NIGHTS_CLIP
    assert list(cleaned["is_short_term"]) == [0.0, 1.0]
    assert list(cleaned["has_reviews"]) == [1.0, 0.0]
    assert cleaned["description_clean"].iloc[0] == "Great place"
