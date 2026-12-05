# Airbnb NYC Nightly Price Prediction

Leakage-free nightly price prediction on Inside Airbnb New York City listings (`19,406` priced listings across `9,641` unique hosts), progressing from OLS residual diagnostics through regularized linear baselines to CatBoost with geospatial features, amenities, NLP ablation (sparse TF-IDF vs. frozen `BAAI/bge-small-en-v1.5` embeddings), native TreeSHAP interpretation, and segmented error analysis.

## Results Summary

All models are evaluated on the same **5-fold `StratifiedGroupKFold`** (`dev`: `15,524` listings) and a single untouched **20% holdout** (`3,882` listings) with **zero `host_id` overlap** and **strictly fold-local preprocessing**. Extreme luxury outliers (`max = $31,538`) are kept in holdout; `RMSE@p99 (<= $2,000)` is reported alongside global metrics.

| Experiment | Features | CV RMSLE (mean ± std) | CV MAE | CV RMSE@p99 | Holdout RMSLE | Holdout MAE | Holdout MAPE | Holdout RMSE@p99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ols_raw` | 17 | `1.354 ± 0.069` | `$188.5` | `$220.1` | `1.402` | `$186.3` | `95.4%` | `$230.9` |
| `ols_log1p` | 17 | `0.606 ± 0.039` | `$162.5` | `$268.5` | `0.591` | `$150.2` | `52.0%` | `$239.3` |
| `ridge_log1p` (+ OHE) | 52 | `0.448 ± 0.020` | `$126.6` | `$181.6` | `0.404` | `$106.7` | `30.5%` | `$167.5` |
| `elasticnet_log1p` (+ OHE) | 52 | `0.448 ± 0.019` | `$127.4` | `$184.7` | `0.406` | `$107.8` | `30.5%` | `$170.8` |
| `catboost_tabular` | 52 | `0.408 ± 0.023` | `$115.8` | `$166.8` | `0.347` | `$91.6` | `24.7%` | `$143.0` |
| `catboost_geo_amenities` | 122 | `0.386 ± 0.014` | `$111.5` | `$161.6` | `0.338` | `$90.3` | `23.9%` | `$140.6` |
| `catboost_geo_amenities_dense` (`bge-small`) | 147 | `0.382 ± 0.020` | `$110.1` | `$157.8` | **`0.332`** | `$87.8` | **`23.5%`** | **`$132.8`** |
| `catboost_geo_amenities_tfidf_dense` | 172 | `0.376 ± 0.016` | `$108.0` | `$155.8` | `0.334` | `$87.2` | `23.7%` | `$134.3` |
| **`catboost_geo_amenities_tfidf` (Best CV)** | **147** | **`0.376 ± 0.013`** | **`$107.9`** | **`$152.8`** | `0.334` | **`$87.1`** | `23.7%` | `$134.2` |

![Model & Feature Ablation](docs/figures/ablation.png)

## Key Findings

1. **Target transformation (`log1p(price)`) is essential for linear models.**
   OLS on raw price suffers from extreme right-skewed residuals (`skew = 20.89`, `kurtosis = 762.5`, `R² = 0.206`). Applying `log1p(price)` reduces residual skewness to `0.69`, kurtosis to `5.6`, lifts OLS `R²` to `0.548`, and cuts CV RMSLE from `1.354` to `0.606`. Duan's smearing estimator degraded CV RMSLE (`0.606 -> 0.643`) due to heavy-tailed log residuals, so plain `expm1` is used as the inverse transform.
2. **Naive `KFold` severely overestimates performance due to `host_id` leakage.**
   `62.5%` of listings belong to multi-listing hosts. Evaluating `catboost_tabular` with naive `KFold` instead of `StratifiedGroupKFold` artificially inflates CV metrics by **`-0.077 RMSLE`** (`0.330` vs. `0.408`), **`-$24.7 MAE`** (`$91.1` vs. `$115.8`), and **`-6.0 pp MAPE`** (`22.9%` vs. `28.9%`).
3. **Sparse lexical TF-IDF beats frozen dense embeddings (`BAAI/bge-small-en-v1.5`) on CV.**
   Both NLP blocks improve over the structured geo + amenities model (`0.386` CV RMSLE). However, nested OOF TF-IDF Ridge + 24-dim SVD achieves the best CV (`0.3759 ± 0.0132`, MAE `$107.9`, RMSE@p99 `$152.8`) with lower fold variance than frozen `bge-small` (`0.3818 ± 0.0198`), and combining both (`0.3763`) yields no additional CV gain. Listing prices depend heavily on specific lexical markers (sub-neighborhood names, *penthouse*, *doorman*, *shared bath*), which TF-IDF captures directly without transformer inference overhead. Model selection follows CV strictly rather than holdout nudges.
4. **Native TreeSHAP confirms engineered domain signals dominate predictions.**
   Top holdout price drivers are `geo_cluster` (`mean|SHAP| = 0.129`, ~13.8% price impact), `tfidf_ridge_oof` (`0.114`, ~12.1%), `minimum_nights` (`0.099`) & `is_short_term` (`0.091`) — exhibiting a sharp discontinuity at **30 nights** matching **NYC Local Law 18** short-term rental restrictions — followed by `bedrooms`, `accommodates`, `license_type`, `dist_times_square_km`, and `bath_privacy`.
5. **Strong accuracy on the core market; systematic underprediction on the ultra-luxury tail.**
   On listings under `$250` (`64.6%` of holdout, `n = 2,506`), the model reaches **`RMSLE = 0.25`**, **`MAPE = 21–23%`**, and **`MAE = $15–35`**. Listings with short descriptions (`<100` chars) have higher error (`RMSLE = 0.390` vs. `0.327`), while ultra-luxury listings (`>$2,000`, `1.1%` of holdout) are systematically underpredicted (`bias = -0.97`, `MAE = $1,745`) due to unobserved visual/design attributes.

## Diagnostics, Interpretability & Error Analysis

### OLS Target Transformation & Final Holdout Residuals
![Residual Diagnostics](docs/figures/residuals.png)

### Native CatBoost TreeSHAP
![TreeSHAP Summary](docs/figures/shap_summary.png)
![TreeSHAP Dependence](docs/figures/shap_dependence.png)

### Segmented Holdout Error Breakdown
![Error Analysis by Segment](docs/figures/error_segments.png)

## Leakage-Free Methodology

- **Column hygiene:** Dropped direct target leaks (`price_quote_*`, `estimated_revenue_l365d`), scraper metadata/URLs, and 100%-empty columns; all cleaning in `data.py` is strictly row-independent.
- **Grouped & stratified splits:** `StratifiedGroupKFold` grouped by `host_id` and stratified on 10 quantile bins of `log1p(price)` for both `80/20` dev/holdout and 5-fold CV.
- **Fold-local feature engineering:** `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, isotropic km `KMeans` (`GeoFeatureExtractor`), top-60 `AmenitiesFeatureExtractor`, `TruncatedSVD`, and `PCA` are fitted strictly inside each `train` fold.
- **Nested OOF text meta-features:** `tfidf_ridge_oof` and `emb_ridge_oof` are computed via an inner 5-fold `StratifiedGroupKFold` by `host_id` inside each `outer_train` fold, preventing vocabulary, scaler, target, and host leakage.
- **Honest holdout protocol:** Holdout is never used for hyperparameter tuning or CatBoost `early_stopping`. Final `dev -> holdout` CatBoost models use `iterations = round(mean(best_iterations_cv) * 1.15)`.

## Limitations

- **Single cross-sectional snapshot:** Built on a single Inside Airbnb NYC scrape (`2026-09-14`), so seasonal demand and dynamic weekend pricing are not modeled.
- **No listing images:** Interior design quality, skyline views, and luxury finishes are major price drivers in the `>$1,000` tail that text and structured features cannot fully capture.
- **Frozen embeddings only:** `BAAI/bge-small-en-v1.5` was evaluated frozen (zero fine-tuning) to stay within an 8 GB RAM / Apple M2 hardware budget; domain fine-tuning could close the gap with TF-IDF.

## Project Structure

```text
src/airbnb_pricing/
├── config.py                  # Paths, constants, leakage drop lists, feature definitions
├── data.py                    # Row-independent cleaning (price, bathrooms, license, HTML, nights)
├── splits.py                  # StratifiedGroupKFold (dev/holdout & CV) + naive KFold check
├── metrics.py                 # RMSLE, RMSE, MAE, MAPE, RMSE@p99, safe_expm1, Duan smearing
├── cli.py                     # Unified CLI: extract-embeddings, run-all, analyze
├── features/
│   ├── tabular.py             # Structured numeric & categorical extraction
│   ├── geo.py                 # Haversine NYC landmark distances + fold-local km KMeans
│   ├── amenities.py           # Fold-local top-K amenity indicators + count
│   ├── tfidf.py               # Nested OOF TF-IDF Ridge + TruncatedSVD
│   └── embeddings.py          # Frozen BGE-small PyTorch extractor + nested OOF Ridge + PCA
├── models/
│   ├── linear.py              # OLS diagnostics (statsmodels), OLS/Ridge/ElasticNet baselines
│   └── catboost_model.py      # CatBoost ablation runner, host leakage check, holdout export
└── analysis/
    ├── shap_analysis.py       # Native CatBoost TreeSHAP on holdout
    ├── error_analysis.py      # Segmented error breakdown & worst-error tables
    └── plots.py               # Publication-ready figures in docs/figures/
tests/                         # 31 unit & integration tests (data, splits, leakage, SHAP)
results/                       # Reproducible JSON metrics, diagnostics, error analysis & parquet
docs/figures/                  # Generated charts
```

## Reproduction

Requires Python `3.12` and [`uv`](https://docs.astral.sh/uv/). Place Inside Airbnb NYC `listings.csv.gz` at `data/raw/listings.csv.gz`.

```bash
# Install dependencies
uv sync --group dev

# Run the full pipeline (linear baselines -> CatBoost & NLP ablation -> SHAP & plots)
uv run airbnb-pricing run-all

# Or run individual stages
uv run airbnb-pricing extract-embeddings
uv run airbnb-pricing analyze

# Run the test suite (31 tests covering cleaning, splits, fold-locality, and SHAP additivity)
uv run pytest -v
```
