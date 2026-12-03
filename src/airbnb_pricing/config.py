"""Project-wide configuration, paths, constants, and column definitions."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "listings.csv.gz"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"

RANDOM_STATE = 42
N_SPLITS = 5
PRICE_QUANTILE_BINS = 10

MAX_NIGHTS_CLIP = 1125.0
MAX_PRED_PRICE = 50_000.0
P99_PRICE_THRESHOLD = 2000.0
DEFAULT_SCRAPE_DATE = "2026-09-14"

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_CACHE_PATH = DATA_PROCESSED_DIR / "bge_small_embeddings.npz"

NYC_BOUNDS = {
    "lat_min": 40.45,
    "lat_max": 40.95,
    "lon_min": -74.30,
    "lon_max": -73.65,
}

# Key NYC landmarks (latitude, longitude) for Haversine distance features
NYC_LANDMARKS: dict[str, tuple[float, float]] = {
    "times_square": (40.7580, -73.9855),
    "central_park": (40.7829, -73.9654),
    "wall_street": (40.7074, -74.0113),
    "williamsburg": (40.7081, -73.9571),
    "jfk_airport": (40.6413, -73.7781),
    "lga_airport": (40.7769, -73.8740),
}

# Columns that directly contain or are derived from the target price (strict leakage)
LEAKAGE_COLUMNS: tuple[str, ...] = (
    "price_quote_checkin_date",
    "price_quote_checkout_date",
    "price_quote_total_price",
    "price_quote_price_per_night",
    "price_quote_raw",
    "estimated_revenue_l365d",
)

# Scraper metadata, URLs, and raw identifiers (never used as model features)
SCRAPER_AND_ID_COLUMNS: tuple[str, ...] = (
    "source",
    "scrape_id",
    "listing_url",
    "picture_url",
    "host_url",
    "host_thumbnail_url",
    "host_picture_url",
    "host_profile_url",
    "host_profile_id",
    "host_name",
    "host_location",
    "last_scraped",
    "calendar_last_scraped",
)

# Columns that are 100% empty or constant on the valid NYC 2026-09-14 subset
EMPTY_OR_CONSTANT_COLUMNS: tuple[str, ...] = (
    "neighborhood_overview",
    "host_since",
    "host_response_time",
    "host_response_rate",
    "host_acceptance_rate",
    "host_neighbourhood",
    "host_total_listings_count",
    "neighbourhood",
    "bathrooms",
    "calendar_updated",
    "instant_bookable",
    "host_verifications",
)

# Metadata columns kept in the cleaned DataFrame for grouping/tracking, never fed as features
METADATA_COLUMNS: tuple[str, ...] = (
    "id",
    "host_id",
    "price",
)

# Base numeric features for tabular models
NUMERIC_FEATURES: tuple[str, ...] = (
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms_num",
    "minimum_nights",
    "maximum_nights",
    "minimum_nights_avg_ntm",
    "maximum_nights_avg_ntm",
    "is_short_term",
    "availability_30",
    "availability_60",
    "availability_90",
    "availability_365",
    "availability_eoy",
    "has_availability",
    "number_of_reviews",
    "number_of_reviews_ltm",
    "number_of_reviews_l30d",
    "number_of_reviews_ly",
    "estimated_occupancy_l365d",
    "reviews_per_month",
    "review_scores_rating",
    "review_scores_accuracy",
    "review_scores_cleanliness",
    "review_scores_checkin",
    "review_scores_communication",
    "review_scores_location",
    "review_scores_value",
    "has_reviews",
    "days_since_first_review",
    "days_since_last_review",
    "host_is_superhost",
    "host_has_profile_pic",
    "host_identity_verified",
    "host_listings_count",
    "hosts_time_as_user_years",
    "hosts_time_as_host_years",
    "calculated_host_listings_count",
    "calculated_host_listings_count_entire_homes",
    "calculated_host_listings_count_private_rooms",
    "calculated_host_listings_count_shared_rooms",
    "latitude",
    "longitude",
    "description_len",
    "name_len",
    "has_description",
)

# Clean non-collinear subset for interpretable OLS diagnostics (no exact linear combinations)
OLS_NUMERIC_FEATURES: tuple[str, ...] = (
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms_num",
    "minimum_nights",
    "is_short_term",
    "availability_365",
    "number_of_reviews",
    "reviews_per_month",
    "review_scores_rating",
    "has_reviews",
    "host_is_superhost",
    "calculated_host_listings_count",
    "hosts_time_as_host_years",
    "latitude",
    "longitude",
    "description_len",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "room_type",
    "property_type",
    "neighbourhood_cleansed",
    "neighbourhood_group_cleansed",
    "license_type",
    "bath_privacy",
)
