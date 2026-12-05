"""CatBoost regression experiments with strictly fold-local features and honest holdout evaluation."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from airbnb_pricing.config import (
    DATA_RAW_PATH,
    EMBEDDING_CACHE_PATH,
    RANDOM_STATE,
    RESULTS_DIR,
)
from airbnb_pricing.data import load_and_clean_listings
from airbnb_pricing.features.amenities import AmenitiesFeatureExtractor
from airbnb_pricing.features.embeddings import (
    extract_or_load_embeddings,
    make_embedding_feature_builder,
)
from airbnb_pricing.features.geo import GeoFeatureExtractor
from airbnb_pricing.features.tabular import extract_tabular_features
from airbnb_pricing.features.tfidf import make_tfidf_feature_builder
from airbnb_pricing.metrics import (
    aggregate_cv_metrics,
    evaluate_predictions,
    merge_metrics_json,
    safe_expm1,
)
from airbnb_pricing.splits import (
    iter_cv_splits,
    iter_naive_kfold_splits,
    make_dev_holdout_split,
)

FeatureBuilder = Callable[
    [pd.DataFrame, pd.DataFrame],
    tuple[pd.DataFrame, pd.DataFrame, list[str]],
]

DEFAULT_CB_PARAMS: dict[str, Any] = {
    "loss_function": "RMSE",
    "eval_metric": "RMSE",
    "learning_rate": 0.05,
    "depth": 6,
    "l2_leaf_reg": 5.0,
    "random_seed": RANDOM_STATE,
    "thread_count": -1,
    "verbose": False,
    "allow_writing_files": False,
}


def make_feature_builder(
    use_geo: bool = False,
    use_amenities: bool = False,
    n_geo_clusters: int = 20,
    amenities_top_k: int = 60,
    amenities_min_freq: int = 20,
    extra_builders: list[FeatureBuilder] | None = None,
) -> FeatureBuilder:
    """Create a fold-local feature builder combining tabular, geo, amenities, and optional NLP blocks."""

    def _build(
        train_df: pd.DataFrame,
        eval_df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
        train_df = train_df.reset_index(drop=True)
        eval_df = eval_df.reset_index(drop=True)

        tr_parts: list[pd.DataFrame] = []
        ev_parts: list[pd.DataFrame] = []
        cat_cols: list[str] = []

        X_tr_tab, _, tab_cats = extract_tabular_features(
            train_df,
            include_categorical=True,
            ols_subset=False,
        )
        X_ev_tab, _, _ = extract_tabular_features(
            eval_df,
            include_categorical=True,
            ols_subset=False,
        )
        tr_parts.append(X_tr_tab)
        ev_parts.append(X_ev_tab)
        cat_cols.extend(tab_cats)

        if use_geo:
            geo = GeoFeatureExtractor(n_clusters=n_geo_clusters, random_state=RANDOM_STATE)
            geo.fit(train_df)
            X_tr_geo, _, geo_cats = geo.transform(train_df)
            X_ev_geo, _, _ = geo.transform(eval_df)
            tr_parts.append(X_tr_geo)
            ev_parts.append(X_ev_geo)
            cat_cols.extend(geo_cats)

        if use_amenities:
            amen = AmenitiesFeatureExtractor(top_k=amenities_top_k, min_freq=amenities_min_freq)
            amen.fit(train_df)
            X_tr_am, _, am_cats = amen.transform(train_df)
            X_ev_am, _, _ = amen.transform(eval_df)
            tr_parts.append(X_tr_am)
            ev_parts.append(X_ev_am)
            cat_cols.extend(am_cats)

        if extra_builders:
            for builder in extra_builders:
                X_tr_ex, X_ev_ex, ex_cats = builder(train_df, eval_df)
                tr_parts.append(X_tr_ex.reset_index(drop=True))
                ev_parts.append(X_ev_ex.reset_index(drop=True))
                cat_cols.extend(ex_cats)

        X_train = pd.concat(tr_parts, axis=1)
        X_eval = pd.concat(ev_parts, axis=1)
        return X_train, X_eval, cat_cols

    return _build


def _run_catboost_cv(
    dev_df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    feature_builder: FeatureBuilder,
    max_iterations: int = 2500,
    early_stopping_rounds: int = 100,
    cb_params: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, float]], list[int], np.ndarray]:
    params = {**DEFAULT_CB_PARAMS, **(cb_params or {})}
    params.pop("iterations", None)
    y_dev = dev_df["price"].to_numpy(dtype=float)
    y_dev_log = np.log1p(y_dev)

    fold_metrics: list[dict[str, float]] = []
    best_iterations: list[int] = []
    oof_preds = np.full(len(dev_df), np.nan, dtype=float)

    for tr_idx, va_idx in splits:
        tr_df = dev_df.iloc[tr_idx].reset_index(drop=True)
        va_df = dev_df.iloc[va_idx].reset_index(drop=True)
        X_tr, X_va, cat_cols = feature_builder(tr_df, va_df)

        tr_pool = Pool(X_tr, y_dev_log[tr_idx], cat_features=cat_cols)
        va_pool = Pool(X_va, y_dev_log[va_idx], cat_features=cat_cols)

        model = CatBoostRegressor(iterations=max_iterations, **params)
        model.fit(
            tr_pool,
            eval_set=va_pool,
            early_stopping_rounds=early_stopping_rounds,
            use_best_model=True,
        )

        best_iter = int(model.get_best_iteration()) + 1
        best_iterations.append(best_iter)

        va_pred = safe_expm1(model.predict(va_pool))
        oof_preds[va_idx] = va_pred
        fold_metrics.append(evaluate_predictions(y_dev[va_idx], va_pred))

    return aggregate_cv_metrics(fold_metrics), best_iterations, oof_preds


def evaluate_catboost_experiment(
    dev_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    feature_builder: FeatureBuilder,
    max_iterations: int = 2500,
    early_stopping_rounds: int = 100,
    cb_params: dict[str, Any] | None = None,
    return_artifacts: bool = False,
) -> dict[str, Any]:
    """Run 5-fold StratifiedGroupKFold CV and honest dev->holdout CatBoost evaluation.

    Holdout is never passed to `eval_set`; the final model is trained on full `dev`
    with `iterations = round(mean(best_iterations_cv) * 1.15)` to account for +25% train size.
    """
    splits = iter_cv_splits(dev_df)
    cv_agg, best_iters, oof_preds = _run_catboost_cv(
        dev_df,
        splits,
        feature_builder,
        max_iterations=max_iterations,
        early_stopping_rounds=early_stopping_rounds,
        cb_params=cb_params,
    )

    final_iterations = min(max_iterations, max(50, round(float(np.mean(best_iters) * 1.15))))
    params = {**DEFAULT_CB_PARAMS, **(cb_params or {})}
    params.pop("iterations", None)

    X_dev, X_ho, cat_cols = feature_builder(dev_df, holdout_df)
    y_dev_log = np.log1p(dev_df["price"].to_numpy(dtype=float))
    y_ho = holdout_df["price"].to_numpy(dtype=float)

    dev_pool = Pool(X_dev, y_dev_log, cat_features=cat_cols)
    ho_pool = Pool(X_ho, cat_features=cat_cols)

    final_model = CatBoostRegressor(iterations=final_iterations, **params)
    final_model.fit(dev_pool)

    ho_preds = safe_expm1(final_model.predict(ho_pool))
    ho_metrics = evaluate_predictions(y_ho, ho_preds)

    result: dict[str, Any] = {
        "cv": cv_agg,
        "holdout": ho_metrics,
        "n_features": int(X_dev.shape[1]),
        "best_iterations_cv": best_iters,
        "final_iterations": final_iterations,
    }
    if return_artifacts:
        result["artifacts"] = {
            "model": final_model,
            "X_holdout": X_ho,
            "cat_cols": cat_cols,
            "holdout_preds": ho_preds,
            "oof_preds": oof_preds,
        }
    return result


def run_leakage_check(
    dev_df: pd.DataFrame,
    max_iterations: int = 2500,
    early_stopping_rounds: int = 100,
    precomputed_grouped: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Quantify host_id leakage by comparing naive KFold vs StratifiedGroupKFold on CatBoost tabular."""
    builder = make_feature_builder(use_geo=False, use_amenities=False)

    if precomputed_grouped is not None:
        grouped_cv = precomputed_grouped["cv"]
        grouped_iters = precomputed_grouped["best_iterations_cv"]
    else:
        grouped_splits = iter_cv_splits(dev_df)
        grouped_cv, grouped_iters, _ = _run_catboost_cv(
            dev_df,
            grouped_splits,
            builder,
            max_iterations=max_iterations,
            early_stopping_rounds=early_stopping_rounds,
        )

    naive_splits = iter_naive_kfold_splits(dev_df)
    naive_cv, naive_iters, _ = _run_catboost_cv(
        dev_df,
        naive_splits,
        builder,
        max_iterations=max_iterations,
        early_stopping_rounds=early_stopping_rounds,
    )

    return {
        "stratified_group_kfold": {
            "cv": grouped_cv,
            "best_iterations_cv": grouped_iters,
        },
        "naive_kfold": {
            "cv": naive_cv,
            "best_iterations_cv": naive_iters,
        },
        "leakage_gap": {
            "rmsle_optimism": float(
                grouped_cv["rmsle"]["mean"] - naive_cv["rmsle"]["mean"]
            ),
            "mae_optimism_usd": float(
                grouped_cv["mae"]["mean"] - naive_cv["mae"]["mean"]
            ),
            "mape_optimism_pp": float(
                grouped_cv["mape"]["mean"] - naive_cv["mape"]["mean"]
            ),
        },
    }


def run_catboost_tabular_stage(
    data_path: Path = DATA_RAW_PATH,
    results_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Execute Task 3.1: CatBoost tabular, CatBoost + geo & amenities, and leakage check."""
    df = load_and_clean_listings(data_path)
    dev_idx, ho_idx = make_dev_holdout_split(df)
    dev_df = df.iloc[dev_idx].reset_index(drop=True)
    holdout_df = df.iloc[ho_idx].reset_index(drop=True)

    cb_tabular = evaluate_catboost_experiment(
        dev_df,
        holdout_df,
        make_feature_builder(use_geo=False, use_amenities=False),
    )
    cb_geo_amen = evaluate_catboost_experiment(
        dev_df,
        holdout_df,
        make_feature_builder(use_geo=True, use_amenities=True),
    )
    leakage = run_leakage_check(dev_df, precomputed_grouped=cb_tabular)

    results_dir.mkdir(parents=True, exist_ok=True)
    merge_metrics_json(
        results_dir / "metrics.json",
        {
            "catboost_tabular": cb_tabular,
            "catboost_geo_amenities": cb_geo_amen,
        },
    )
    (results_dir / "leakage_check.json").write_text(
        json.dumps(leakage, indent=2) + "\n",
        encoding="utf-8",
    )

    return {
        "catboost_tabular": cb_tabular,
        "catboost_geo_amenities": cb_geo_amen,
        "leakage_check": leakage,
    }


def run_catboost_tfidf_stage(
    data_path: Path = DATA_RAW_PATH,
    results_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Execute Task 4.1: CatBoost + geo + amenities + fold-local TF-IDF (Experiment 6)."""
    df = load_and_clean_listings(data_path)
    dev_idx, ho_idx = make_dev_holdout_split(df)
    dev_df = df.iloc[dev_idx].reset_index(drop=True)
    holdout_df = df.iloc[ho_idx].reset_index(drop=True)

    cb_tfidf = evaluate_catboost_experiment(
        dev_df,
        holdout_df,
        make_feature_builder(
            use_geo=True,
            use_amenities=True,
            extra_builders=[make_tfidf_feature_builder()],
        ),
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    merge_metrics_json(
        results_dir / "metrics.json",
        {"catboost_geo_amenities_tfidf": cb_tfidf},
    )
    return {"catboost_geo_amenities_tfidf": cb_tfidf}


def save_holdout_predictions(
    holdout_df: pd.DataFrame,
    preds: np.ndarray,
    model_name: str,
    path: Path,
) -> None:
    """Persist holdout predictions alongside key metadata columns for error analysis."""
    keep_cols = [
        c
        for c in (
            "id",
            "host_id",
            "price",
            "neighbourhood_group_cleansed",
            "neighbourhood_cleansed",
            "room_type",
            "property_type",
            "accommodates",
            "bedrooms",
            "minimum_nights",
            "description_len",
            "name_clean",
        )
        if c in holdout_df.columns
    ]
    out_df = holdout_df[keep_cols].copy()
    out_df["pred_price"] = np.asarray(preds, dtype=float)
    out_df["model_name"] = model_name
    out_df["error"] = out_df["pred_price"] - out_df["price"]
    out_df["abs_error"] = np.abs(out_df["error"])
    out_df["log_error"] = np.log1p(out_df["pred_price"]) - np.log1p(out_df["price"])
    path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(path, index=False)


def run_catboost_embeddings_stage(
    data_path: Path = DATA_RAW_PATH,
    cache_path: Path = EMBEDDING_CACHE_PATH,
    results_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Execute Task 4.2: extract/load BGE embeddings, run Experiments 7 & 8, save best holdout preds."""
    df = load_and_clean_listings(data_path)
    ids, embeddings = extract_or_load_embeddings(df, cache_path=cache_path)

    dev_idx, ho_idx = make_dev_holdout_split(df)
    dev_df = df.iloc[dev_idx].reset_index(drop=True)
    holdout_df = df.iloc[ho_idx].reset_index(drop=True)

    emb_builder = make_embedding_feature_builder(ids=ids, embeddings=embeddings)

    cb_dense = evaluate_catboost_experiment(
        dev_df,
        holdout_df,
        make_feature_builder(
            use_geo=True,
            use_amenities=True,
            extra_builders=[emb_builder],
        ),
        return_artifacts=True,
    )
    cb_tfidf_dense = evaluate_catboost_experiment(
        dev_df,
        holdout_df,
        make_feature_builder(
            use_geo=True,
            use_amenities=True,
            extra_builders=[make_tfidf_feature_builder(), emb_builder],
        ),
        return_artifacts=True,
    )

    dense_metrics = {k: v for k, v in cb_dense.items() if k != "artifacts"}
    tfidf_dense_metrics = {k: v for k, v in cb_tfidf_dense.items() if k != "artifacts"}

    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = results_dir / "metrics.json"
    merge_metrics_json(
        metrics_path,
        {
            "catboost_geo_amenities_dense": dense_metrics,
            "catboost_geo_amenities_tfidf_dense": tfidf_dense_metrics,
        },
    )

    # Select best CatBoost model strictly by CV RMSLE mean (never by holdout)
    catboost_builders: dict[str, FeatureBuilder] = {
        "catboost_tabular": make_feature_builder(use_geo=False, use_amenities=False),
        "catboost_geo_amenities": make_feature_builder(use_geo=True, use_amenities=True),
        "catboost_geo_amenities_tfidf": make_feature_builder(
            use_geo=True,
            use_amenities=True,
            extra_builders=[make_tfidf_feature_builder()],
        ),
        "catboost_geo_amenities_dense": make_feature_builder(
            use_geo=True,
            use_amenities=True,
            extra_builders=[emb_builder],
        ),
        "catboost_geo_amenities_tfidf_dense": make_feature_builder(
            use_geo=True,
            use_amenities=True,
            extra_builders=[make_tfidf_feature_builder(), emb_builder],
        ),
    }

    all_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    candidates = {
        name: m["cv"]["rmsle"]["mean"]
        for name, m in all_metrics.items()
        if name in catboost_builders and isinstance(m, dict) and "cv" in m and "rmsle" in m["cv"]
    }
    if not candidates:
        raise ValueError("No registered CatBoost experiments found in metrics.json.")
    best_model_name = min(candidates, key=candidates.__getitem__)

    if best_model_name == "catboost_geo_amenities_tfidf_dense":
        best_preds = cb_tfidf_dense["artifacts"]["holdout_preds"]
    elif best_model_name == "catboost_geo_amenities_dense":
        best_preds = cb_dense["artifacts"]["holdout_preds"]
    else:
        res_win = evaluate_catboost_experiment(
            dev_df,
            holdout_df,
            catboost_builders[best_model_name],
            return_artifacts=True,
        )
        best_preds = res_win["artifacts"]["holdout_preds"]

    save_holdout_predictions(
        holdout_df,
        best_preds,
        model_name=best_model_name,
        path=results_dir / "holdout_predictions.parquet",
    )

    return {
        "catboost_geo_amenities_dense": dense_metrics,
        "catboost_geo_amenities_tfidf_dense": tfidf_dense_metrics,
        "best_model_name": best_model_name,
    }


def _print_experiment_summary(name: str, res: dict[str, Any]) -> None:
    cv = res["cv"]
    ho = res["holdout"]
    print(
        f"{name:36s} ({res['n_features']:3d} feats, iters={res['final_iterations']:4d}) | "
        f"CV RMSLE={cv['rmsle']['mean']:.4f}±{cv['rmsle']['std']:.4f}, "
        f"MAE=${cv['mae']['mean']:.1f}, MAPE={cv['mape']['mean']:.1f}%, "
        f"RMSE@p99=${cv['rmse_p99']['mean']:.1f} || "
        f"HO RMSLE={ho['rmsle']:.4f}, MAE=${ho['mae']:.1f}, "
        f"MAPE={ho['mape']:.1f}%, RMSE@p99=${ho['rmse_p99']:.1f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run CatBoost pricing experiments.")
    parser.add_argument(
        "--stage",
        choices=("tabular", "tfidf", "embeddings"),
        default="tabular",
        help="Experiment stage to execute.",
    )
    args = parser.parse_args()

    if args.stage == "tabular":
        out = run_catboost_tabular_stage()
        print("=== CatBoost Tabular & Geo/Amenities (CV mean | Holdout) ===")
        for name in ("catboost_tabular", "catboost_geo_amenities"):
            _print_experiment_summary(name, out[name])

        lk = out["leakage_check"]
        print("\n=== Host ID Leakage Check (dev 5-fold CV) ===")
        print(
            f"StratifiedGroupKFold: RMSLE={lk['stratified_group_kfold']['cv']['rmsle']['mean']:.4f}, "
            f"MAE=${lk['stratified_group_kfold']['cv']['mae']['mean']:.1f}, "
            f"MAPE={lk['stratified_group_kfold']['cv']['mape']['mean']:.1f}%"
        )
        print(
            f"Naive KFold:          RMSLE={lk['naive_kfold']['cv']['rmsle']['mean']:.4f}, "
            f"MAE=${lk['naive_kfold']['cv']['mae']['mean']:.1f}, "
            f"MAPE={lk['naive_kfold']['cv']['mape']['mean']:.1f}%"
        )
        gap = lk["leakage_gap"]
        print(
            f"Leakage optimism:     dRMSLE={gap['rmsle_optimism']:+.4f}, "
            f"dMAE=${gap['mae_optimism_usd']:+.1f}, dMAPE={gap['mape_optimism_pp']:+.2f} pp"
        )
    elif args.stage == "tfidf":
        out = run_catboost_tfidf_stage()
        print("=== CatBoost + Geo/Amenities + TF-IDF (CV mean | Holdout) ===")
        _print_experiment_summary(
            "catboost_geo_amenities_tfidf", out["catboost_geo_amenities_tfidf"]
        )
    elif args.stage == "embeddings":
        out = run_catboost_embeddings_stage()
        print("=== CatBoost + Dense Embeddings & Combined NLP (CV mean | Holdout) ===")
        for name in (
            "catboost_geo_amenities_dense",
            "catboost_geo_amenities_tfidf_dense",
        ):
            _print_experiment_summary(name, out[name])
        print(f"\nBest CV model saved to results/holdout_predictions.parquet: {out['best_model_name']}")
