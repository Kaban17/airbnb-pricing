"""Linear baselines (OLS raw/log1p, Ridge, ElasticNet) and OLS residual diagnostics."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import jarque_bera, kurtosis, skew
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

from airbnb_pricing.config import DATA_RAW_PATH, MAX_PRED_PRICE, RANDOM_STATE, RESULTS_DIR
from airbnb_pricing.data import load_and_clean_listings
from airbnb_pricing.features.tabular import extract_tabular_features
from airbnb_pricing.metrics import (
    aggregate_cv_metrics,
    compute_duan_smearing,
    evaluate_predictions,
    safe_expm1,
)
from airbnb_pricing.splits import iter_cv_splits, make_dev_holdout_split


def _build_numeric_pipeline(estimator: Any) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    )


def _build_full_tabular_pipeline(
    num_cols: list[str],
    cat_cols: list[str],
    estimator: Any,
) -> Pipeline:
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=5,
                    sparse_output=True,
                ),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )
    return Pipeline(steps=[("prep", preprocessor), ("model", estimator)])


def run_ols_diagnostics(dev_df: pd.DataFrame) -> dict[str, Any]:
    """Run statsmodels OLS diagnostics on `dev_df` for raw price vs log1p(price)."""
    X_df, num_cols, _ = extract_tabular_features(
        dev_df,
        include_categorical=False,
        ols_subset=True,
    )
    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X_df[num_cols])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imp)

    X_raw_const = sm.add_constant(X_imp, has_constant="add")
    X_scaled_const = sm.add_constant(X_scaled, has_constant="add")

    # VIF is scale-invariant; compute on standardized matrix for numerical stability
    vifs = {
        col: float(variance_inflation_factor(X_scaled_const, idx + 1))
        for idx, col in enumerate(num_cols)
    }
    top_vifs = dict(sorted(vifs.items(), key=lambda kv: kv[1], reverse=True)[:5])

    cond_raw = float(np.linalg.cond(X_raw_const))
    cond_scaled = float(np.linalg.cond(X_scaled_const))

    y_raw = dev_df["price"].to_numpy(dtype=float)
    y_log = np.log1p(y_raw)

    diagnostics: dict[str, Any] = {
        "n_obs": int(len(dev_df)),
        "n_features": len(num_cols),
        "features": num_cols,
        "condition_number_raw": cond_raw,
        "condition_number_scaled": cond_scaled,
        "max_vif": float(max(vifs.values())),
        "top_vifs": top_vifs,
    }

    for label, target in (("ols_raw", y_raw), ("ols_log1p", y_log)):
        fit = sm.OLS(target, X_scaled_const).fit()
        resid = np.asarray(fit.resid, dtype=float)
        jb_stat, jb_p = jarque_bera(resid)
        bp_lm, bp_p, _, _ = het_breuschpagan(resid, X_scaled_const)

        entry: dict[str, float] = {
            "r_squared": float(fit.rsquared),
            "adj_r_squared": float(fit.rsquared_adj),
            "f_statistic": float(fit.fvalue),
            "f_pvalue": float(fit.f_pvalue),
            "aic": float(fit.aic),
            "bic": float(fit.bic),
            "resid_skew": float(skew(resid)),
            "resid_kurtosis": float(kurtosis(resid, fisher=False)),
            "jarque_bera_stat": float(jb_stat),
            "jarque_bera_pvalue": float(jb_p),
            "breusch_pagan_lm": float(bp_lm),
            "breusch_pagan_pvalue": float(bp_p),
        }
        if label == "ols_log1p":
            # Jacobian adjustment (+2 * sum(log(1 + y))) makes log1p AIC comparable to raw-scale AIC
            jacobian_term = float(2.0 * np.sum(y_log))
            entry["aic_jacobian_adjusted"] = float(fit.aic + jacobian_term)
        diagnostics[label] = entry

    return diagnostics


def _cv_score_pipeline(
    dev_df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    X_dev: pd.DataFrame,
    pipeline_factory: Callable[[], Pipeline],
    log_target: bool = True,
    use_smearing: bool = False,
) -> tuple[dict[str, dict[str, float]], list[float]]:
    y_dev = dev_df["price"].to_numpy(dtype=float)
    y_dev_fit = np.log1p(y_dev) if log_target else y_dev

    fold_metrics: list[dict[str, float]] = []
    smearing_factors: list[float] = []

    for tr_idx, va_idx in splits:
        pipe = pipeline_factory()
        pipe.fit(X_dev.iloc[tr_idx], y_dev_fit[tr_idx])
        va_pred_raw = pipe.predict(X_dev.iloc[va_idx])

        if log_target:
            smearing = 1.0
            if use_smearing:
                tr_pred_log = pipe.predict(X_dev.iloc[tr_idx])
                smearing = compute_duan_smearing(y_dev_fit[tr_idx], tr_pred_log)
                smearing_factors.append(smearing)
            va_pred = safe_expm1(va_pred_raw, smearing=smearing)
        else:
            va_pred = np.clip(va_pred_raw, 1.0, MAX_PRED_PRICE)

        fold_metrics.append(evaluate_predictions(y_dev[va_idx], va_pred))

    return aggregate_cv_metrics(fold_metrics), smearing_factors


def _fit_holdout_pipeline(
    dev_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    X_dev: pd.DataFrame,
    X_holdout: pd.DataFrame,
    pipeline_factory: Callable[[], Pipeline],
    log_target: bool = True,
    use_smearing: bool = False,
) -> dict[str, float]:
    y_dev = dev_df["price"].to_numpy(dtype=float)
    y_holdout = holdout_df["price"].to_numpy(dtype=float)
    y_dev_fit = np.log1p(y_dev) if log_target else y_dev

    final_pipe = pipeline_factory()
    final_pipe.fit(X_dev, y_dev_fit)
    ho_pred_raw = final_pipe.predict(X_holdout)

    if log_target:
        smearing = 1.0
        if use_smearing:
            dev_pred_log = final_pipe.predict(X_dev)
            smearing = compute_duan_smearing(y_dev_fit, dev_pred_log)
        ho_pred = safe_expm1(ho_pred_raw, smearing=smearing)
    else:
        ho_pred = np.clip(ho_pred_raw, 1.0, MAX_PRED_PRICE)

    return evaluate_predictions(y_holdout, ho_pred)


def _cv_and_holdout_pipeline(
    dev_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    X_dev: pd.DataFrame,
    X_holdout: pd.DataFrame,
    pipeline_factory: Callable[[], Pipeline],
    log_target: bool = True,
    use_smearing: bool = False,
) -> dict[str, Any]:
    cv_agg, smearing_factors = _cv_score_pipeline(
        dev_df,
        splits,
        X_dev,
        pipeline_factory,
        log_target=log_target,
        use_smearing=use_smearing,
    )
    ho_metrics = _fit_holdout_pipeline(
        dev_df,
        holdout_df,
        X_dev,
        X_holdout,
        pipeline_factory,
        log_target=log_target,
        use_smearing=use_smearing,
    )
    result: dict[str, Any] = {"cv": cv_agg, "holdout": ho_metrics}
    if use_smearing and smearing_factors:
        result["smearing_cv_mean"] = float(np.mean(smearing_factors))
    return result


def _tune_alpha_and_evaluate(
    dev_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    X_dev: pd.DataFrame,
    X_holdout: pd.DataFrame,
    alphas: tuple[float, ...],
    make_pipeline: Callable[[float], Pipeline],
    extra_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not alphas:
        raise ValueError("alphas grid must not be empty.")

    best_alpha = alphas[0]
    best_cv: dict[str, dict[str, float]] | None = None
    best_score = float("inf")

    for alpha in alphas:
        cv_agg, _ = _cv_score_pipeline(
            dev_df,
            splits,
            X_dev,
            pipeline_factory=lambda a=alpha: make_pipeline(a),
            log_target=True,
        )
        score = cv_agg["rmsle"]["mean"]
        if score < best_score:
            best_score = score
            best_alpha = alpha
            best_cv = cv_agg

    assert best_cv is not None
    ho_metrics = _fit_holdout_pipeline(
        dev_df,
        holdout_df,
        X_dev,
        X_holdout,
        pipeline_factory=lambda a=best_alpha: make_pipeline(a),
        log_target=True,
    )
    selected: dict[str, Any] = {"alpha": best_alpha}
    if extra_params:
        selected.update(extra_params)
    return {"cv": best_cv, "holdout": ho_metrics, "selected_params": selected}


def evaluate_linear_models(
    dev_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    ridge_alphas: tuple[float, ...] = (1.0, 10.0, 50.0, 100.0, 300.0),
    enet_alphas: tuple[float, ...] = (0.0001, 0.0005, 0.002, 0.01),
) -> dict[str, Any]:
    """Run Experiments 1-3 (OLS raw, OLS log1p, OLS log1p+smearing, Ridge, ElasticNet)."""
    splits = iter_cv_splits(dev_df)

    # Experiments 1 & 2: clean OLS numeric subset
    X_ols_dev, _, _ = extract_tabular_features(dev_df, include_categorical=False, ols_subset=True)
    X_ols_ho, _, _ = extract_tabular_features(holdout_df, include_categorical=False, ols_subset=True)

    results: dict[str, Any] = {}
    results["ols_raw"] = _cv_and_holdout_pipeline(
        dev_df,
        holdout_df,
        splits,
        X_ols_dev,
        X_ols_ho,
        pipeline_factory=lambda: _build_numeric_pipeline(LinearRegression()),
        log_target=False,
    )
    results["ols_log1p"] = _cv_and_holdout_pipeline(
        dev_df,
        holdout_df,
        splits,
        X_ols_dev,
        X_ols_ho,
        pipeline_factory=lambda: _build_numeric_pipeline(LinearRegression()),
        log_target=True,
        use_smearing=False,
    )
    results["ols_log1p_smearing"] = _cv_and_holdout_pipeline(
        dev_df,
        holdout_df,
        splits,
        X_ols_dev,
        X_ols_ho,
        pipeline_factory=lambda: _build_numeric_pipeline(LinearRegression()),
        log_target=True,
        use_smearing=True,
    )

    # Experiment 3: full tabular numeric + categorical features with Ridge & ElasticNet
    X_tab_dev, num_cols, cat_cols = extract_tabular_features(
        dev_df,
        include_categorical=True,
        ols_subset=False,
    )
    X_tab_ho, _, _ = extract_tabular_features(
        holdout_df,
        include_categorical=True,
        ols_subset=False,
    )

    results["ridge_log1p"] = _tune_alpha_and_evaluate(
        dev_df,
        holdout_df,
        splits,
        X_tab_dev,
        X_tab_ho,
        alphas=ridge_alphas,
        make_pipeline=lambda a: _build_full_tabular_pipeline(
            num_cols,
            cat_cols,
            Ridge(alpha=a, random_state=RANDOM_STATE),
        ),
    )
    results["elasticnet_log1p"] = _tune_alpha_and_evaluate(
        dev_df,
        holdout_df,
        splits,
        X_tab_dev,
        X_tab_ho,
        alphas=enet_alphas,
        make_pipeline=lambda a: _build_full_tabular_pipeline(
            num_cols,
            cat_cols,
            ElasticNet(alpha=a, l1_ratio=0.5, max_iter=3000, random_state=RANDOM_STATE),
        ),
        extra_params={"l1_ratio": 0.5},
    )

    return results


def _merge_metrics_json(path: Path, updates: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
    existing.update(updates)
    path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")


def run_linear_stage(data_path: Path = DATA_RAW_PATH, results_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    """Execute Task 2.1 end-to-end and persist diagnostics and metrics."""
    df = load_and_clean_listings(data_path)
    dev_idx, ho_idx = make_dev_holdout_split(df)
    dev_df = df.iloc[dev_idx].reset_index(drop=True)
    holdout_df = df.iloc[ho_idx].reset_index(drop=True)

    diagnostics = run_ols_diagnostics(dev_df)
    linear_results = evaluate_linear_models(dev_df, holdout_df)

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "ols_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2) + "\n",
        encoding="utf-8",
    )
    _merge_metrics_json(results_dir / "metrics.json", linear_results)

    return {"diagnostics": diagnostics, "metrics": linear_results}


if __name__ == "__main__":
    out = run_linear_stage()
    diag = out["diagnostics"]
    print("=== OLS Diagnostics (dev) ===")
    print(
        f"Raw  -> R2={diag['ols_raw']['r_squared']:.4f}, "
        f"Skew={diag['ols_raw']['resid_skew']:.2f}, "
        f"Kurt={diag['ols_raw']['resid_kurtosis']:.1f}, "
        f"BP_LM={diag['ols_raw']['breusch_pagan_lm']:.1f} (p={diag['ols_raw']['breusch_pagan_pvalue']:.2e})"
    )
    print(
        f"Log  -> R2={diag['ols_log1p']['r_squared']:.4f}, "
        f"Skew={diag['ols_log1p']['resid_skew']:.2f}, "
        f"Kurt={diag['ols_log1p']['resid_kurtosis']:.1f}, "
        f"BP_LM={diag['ols_log1p']['breusch_pagan_lm']:.1f} (p={diag['ols_log1p']['breusch_pagan_pvalue']:.2e})"
    )
    print(
        f"CondNo (raw/scaled)={diag['condition_number_raw']:.1f}/{diag['condition_number_scaled']:.1f}, "
        f"Max VIF={diag['max_vif']:.2f}, Top VIFs={diag['top_vifs']}"
    )
    print("\n=== Linear Models Summary (CV mean | Holdout) ===")
    for name, res in out["metrics"].items():
        cv = res["cv"]
        ho = res["holdout"]
        print(
            f"{name:20s} | CV RMSLE={cv['rmsle']['mean']:.4f}±{cv['rmsle']['std']:.4f}, "
            f"MAE=${cv['mae']['mean']:.1f}, MAPE={cv['mape']['mean']:.1f}%, "
            f"RMSE=${cv['rmse']['mean']:.1f}, RMSE@p99=${cv['rmse_p99']['mean']:.1f} "
            f"|| HO RMSLE={ho['rmsle']:.4f}, MAE=${ho['mae']:.1f}, MAPE={ho['mape']:.1f}%, RMSE@p99=${ho['rmse_p99']:.1f}"
        )
