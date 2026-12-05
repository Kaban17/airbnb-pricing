"""Publication-ready matplotlib/seaborn plots for ablation, residuals, SHAP, and error analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm

from airbnb_pricing.analysis.error_analysis import save_error_analysis
from airbnb_pricing.analysis.shap_analysis import run_holdout_shap_analysis
from airbnb_pricing.config import DATA_RAW_PATH, FIGURES_DIR, RESULTS_DIR
from airbnb_pricing.features.tabular import extract_tabular_features

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "ols_log1p": "OLS (log1p)",
    "ridge_log1p": "Ridge (log1p + OHE)",
    "catboost_tabular": "CatBoost (Tabular)",
    "catboost_geo_amenities": "CatBoost (+Geo & Amenities)",
    "catboost_geo_amenities_dense": "CatBoost (+BGE-small)",
    "catboost_geo_amenities_tfidf_dense": "CatBoost (+TF-IDF & BGE)",
    "catboost_geo_amenities_tfidf": "CatBoost (+TF-IDF) [Best CV]",
}


def plot_ablation(
    metrics: dict[str, Any],
    leakage: dict[str, Any] | None,
    output_path: Path,
) -> None:
    """Plot CV & Holdout RMSLE, MAE, and RMSE@p99 progression across the ablation ladder."""
    ordered_keys = [k for k in MODEL_DISPLAY_NAMES if k in metrics]
    labels = [MODEL_DISPLAY_NAMES[k] for k in ordered_keys]
    y_pos = np.arange(len(ordered_keys))

    cv_rmsle = [metrics[k]["cv"]["rmsle"]["mean"] for k in ordered_keys]
    cv_std = [metrics[k]["cv"]["rmsle"]["std"] for k in ordered_keys]
    ho_rmsle = [metrics[k]["holdout"]["rmsle"] for k in ordered_keys]
    ho_mae = [metrics[k]["holdout"]["mae"] for k in ordered_keys]
    ho_p99 = [metrics[k]["holdout"]["rmse_p99"] for k in ordered_keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True)

    bar_h = 0.36
    ax1.barh(
        y_pos - bar_h / 2,
        cv_rmsle,
        xerr=cv_std,
        height=bar_h,
        color="#2b6cb0",
        alpha=0.9,
        capsize=3,
        label="5-fold CV (mean ± std)",
    )
    ax1.barh(
        y_pos + bar_h / 2,
        ho_rmsle,
        height=bar_h,
        color="#dd6b20",
        alpha=0.9,
        label="Holdout (20% unseen hosts)",
    )
    for i, (cv_v, ho_v) in enumerate(zip(cv_rmsle, ho_rmsle)):
        ax1.text(cv_v + cv_std[i] + 0.008, i - bar_h / 2, f"{cv_v:.3f}", va="center", fontsize=8.5)
        ax1.text(ho_v + 0.008, i + bar_h / 2, f"{ho_v:.3f}", va="center", fontsize=8.5)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("RMSLE (lower is better)")
    ax1.set_title("Log-Scale Error (RMSLE)")
    ax1.set_xlim(0.25, max(cv_rmsle) + 0.11)
    ax1.legend(loc="lower right", frameon=True, fontsize=8.5)

    ax2.barh(
        y_pos - bar_h / 2,
        ho_mae,
        height=bar_h,
        color="#2f855a",
        alpha=0.9,
        label="Holdout MAE ($)",
    )
    ax2.barh(
        y_pos + bar_h / 2,
        ho_p99,
        height=bar_h,
        color="#805ad5",
        alpha=0.85,
        label="Holdout RMSE@p99 (<= 2,000 USD)",
    )
    for i, (m_v, p_v) in enumerate(zip(ho_mae, ho_p99)):
        ax2.text(m_v + 2.5, i - bar_h / 2, f"${m_v:.0f}", va="center", fontsize=8.5)
        ax2.text(p_v + 2.5, i + bar_h / 2, f"${p_v:.0f}", va="center", fontsize=8.5)

    ax2.set_xlabel("Dollar Error (USD, lower is better)")
    ax2.set_title("Holdout Dollar Error (MAE & RMSE@p99)")
    ax2.set_xlim(0, max(ho_p99) + 42)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.5)

    subtitle = "Baseline OLS (raw price) omitted from scale: CV RMSLE = 1.354"
    if leakage and "leakage_gap" in leakage:
        gap = leakage["leakage_gap"]
        subtitle += (
            f"  |  Naive KFold host leakage optimism: "
            f"-{gap['rmsle_optimism']:.3f} RMSLE (-{gap['mape_optimism_pp']:.1f} pp MAPE)"
        )
    fig.suptitle(
        "Airbnb NYC Pricing — Feature & Model Ablation (StratifiedGroupKFold by host_id)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(0.5, 0.925, subtitle, ha="center", fontsize=9.2, color="#4a5568")

    plt.tight_layout(rect=(0, 0, 1, 0.90))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_residuals(
    dev_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    ols_diag: dict[str, Any],
    output_path: Path,
) -> None:
    """Plot OLS raw vs log1p residual diagnostics and final CatBoost holdout residual behavior."""
    X_ols, _, _ = extract_tabular_features(dev_df, include_categorical=False, ols_subset=True)
    X_imp = X_ols.fillna(X_ols.median(numeric_only=True))
    X_sm = sm.add_constant(X_imp, has_constant="add")
    y_raw = dev_df["price"].to_numpy(dtype=float)
    y_log = np.log1p(y_raw)

    res_raw = sm.OLS(y_raw, X_sm).fit().resid.to_numpy(dtype=float)
    res_log = sm.OLS(y_log, X_sm).fit().resid.to_numpy(dtype=float)
    z_raw = (res_raw - np.mean(res_raw)) / np.std(res_raw)
    z_log = (res_log - np.mean(res_log)) / np.std(res_log)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    # 1. OLS raw standardized residuals
    ax = axes[0, 0]
    clipped_raw = np.clip(z_raw, -5, 5)
    ax.hist(clipped_raw, bins=60, density=True, color="#c53030", alpha=0.75)
    x_grid = np.linspace(-5, 5, 200)
    ax.plot(x_grid, np.exp(-0.5 * x_grid**2) / np.sqrt(2 * np.pi), "k--", lw=1.5, label="N(0, 1)")
    ax.set_title(
        f"OLS Raw Price — Standardized Residuals\n"
        f"Skew = {ols_diag['ols_raw']['resid_skew']:.2f}, "
        f"Kurtosis = {ols_diag['ols_raw']['resid_kurtosis']:.1f}, "
        f"R² = {ols_diag['ols_raw']['r_squared']:.3f}"
    )
    ax.set_xlabel("Standardized residual (clipped to [-5, 5] for display)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8.5)

    # 2. OLS log1p standardized residuals
    ax = axes[0, 1]
    clipped_log = np.clip(z_log, -5, 5)
    ax.hist(clipped_log, bins=60, density=True, color="#2b6cb0", alpha=0.75)
    ax.plot(x_grid, np.exp(-0.5 * x_grid**2) / np.sqrt(2 * np.pi), "k--", lw=1.5, label="N(0, 1)")
    ax.set_title(
        f"OLS log1p(Price) — Standardized Residuals\n"
        f"Skew = {ols_diag['ols_log1p']['resid_skew']:.2f}, "
        f"Kurtosis = {ols_diag['ols_log1p']['resid_kurtosis']:.1f}, "
        f"R² = {ols_diag['ols_log1p']['r_squared']:.3f}"
    )
    ax.set_xlabel("Standardized residual (clipped to [-5, 5])")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8.5)

    # 3. Final CatBoost Holdout Actual vs Predicted (log-log)
    ax = axes[1, 0]
    y_true = pred_df["price"].to_numpy(dtype=float)
    y_pred = pred_df["pred_price"].to_numpy(dtype=float)
    ax.scatter(y_true, y_pred, s=8, alpha=0.30, color="#2f855a", edgecolors="none")
    lo, hi = 15.0, max(float(np.max(y_true)), float(np.max(y_pred))) * 1.1
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.3, label="Perfect prediction (y = x)")
    ax.axvline(2000.0, color="#c53030", ls=":", lw=1.2, label="p99 tail threshold ($2,000)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Actual Nightly Price (USD, log scale)")
    ax.set_ylabel("Predicted Nightly Price (USD, log scale)")
    ax.set_title("Final CatBoost (+TF-IDF) — Holdout Actual vs. Predicted")
    ax.legend(loc="upper left", fontsize=8.5)

    # 4. Final CatBoost Holdout log-residuals vs predicted log-price
    ax = axes[1, 1]
    log_pred = np.log1p(y_pred)
    log_err = np.log1p(y_pred) - np.log1p(y_true)
    ax.scatter(log_pred, log_err, s=8, alpha=0.30, color="#805ad5", edgecolors="none")
    ax.axhline(0.0, color="k", ls="--", lw=1.2)
    ax.set_ylim(-2.5, 2.5)
    ax.set_xlabel("Predicted log1p(Price)")
    ax.set_ylabel("Log Residual: log1p(Pred) - log1p(Actual)")
    ax.set_title(
        f"Final CatBoost (+TF-IDF) — Holdout Log Residuals\n"
        f"Mean bias = {np.mean(log_err):+.4f}, Std = {np.std(log_err):.4f}"
    )

    fig.suptitle(
        "Target Transformation Diagnostics (OLS) & Final Holdout Residual Behavior",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_shap_summary(
    shap_values: np.ndarray,
    X_holdout: pd.DataFrame,
    cat_cols: list[str],
    output_path: Path,
    top_k: int = 18,
) -> None:
    """Plot Top-K mean |SHAP| bar chart alongside a direction-of-effect beeswarm."""
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    order = np.argsort(mean_abs)[::-1][:top_k]
    feat_names = [X_holdout.columns[int(i)] for i in order]
    top_means = mean_abs[order]
    cat_set = set(cat_cols)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 7.2), sharey=True)
    y_pos = np.arange(len(order))

    # Left: Mean |SHAP| bar chart
    colors = ["#dd6b20" if f.startswith("tfidf_") else "#2b6cb0" for f in feat_names]
    ax1.barh(y_pos, top_means, color=colors, alpha=0.9)
    for i, val in enumerate(top_means):
        pct = np.expm1(val) * 100.0
        ax1.text(val + 0.003, i, f"{val:.3f} (~{pct:.0f}%)", va="center", fontsize=8.3)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(feat_names, fontsize=9.2)
    ax1.invert_yaxis()
    ax1.set_xlabel("Mean |SHAP value| (log1p price units)")
    ax1.set_title("Global Feature Importance (Orange = NLP TF-IDF)")
    ax1.set_xlim(0, float(np.max(top_means)) * 1.28)

    # Right: Beeswarm (subsample up to 1500 points for crispness)
    rng = np.random.default_rng(42)
    n_rows = shap_values.shape[0]
    sample_idx = rng.choice(n_rows, size=min(1500, n_rows), replace=False)

    cmap = plt.get_cmap("coolwarm")
    for row_i, feat_idx in enumerate(order):
        fname = X_holdout.columns[int(feat_idx)]
        sv = shap_values[sample_idx, int(feat_idx)]
        jitter = rng.uniform(-0.24, 0.24, size=len(sv))
        if fname in cat_set:
            ax2.scatter(sv, row_i + jitter, s=7, alpha=0.35, color="#718096", edgecolors="none")
        else:
            vals = pd.to_numeric(X_holdout[fname].iloc[sample_idx], errors="coerce").to_numpy(dtype=float)
            finite = np.isfinite(vals)
            normed = np.full_like(vals, 0.5)
            if finite.any():
                lo_q, hi_q = np.nanpercentile(vals[finite], [2, 98])
                denom = hi_q - lo_q if hi_q > lo_q else 1.0
                normed[finite] = np.clip((vals[finite] - lo_q) / denom, 0.0, 1.0)
            ax2.scatter(
                sv,
                row_i + jitter,
                s=7,
                alpha=0.45,
                c=normed,
                cmap=cmap,
                vmin=0.0,
                vmax=1.0,
                edgecolors="none",
            )

    ax2.axvline(0.0, color="k", ls="--", lw=1.0)
    ax2.set_xlabel("SHAP value (impact on log1p(price))")
    ax2.set_title("SHAP Impact Distribution (Blue = Low, Red = High, Grey = Cat)")

    fig.suptitle(
        "Native CatBoost TreeSHAP — Top Price Drivers on Unseen Holdout",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_shap_dependence(
    shap_values: np.ndarray,
    X_holdout: pd.DataFrame,
    cat_cols: list[str],
    output_path: Path,
) -> None:
    """Plot 2x2 SHAP dependence panels for key numeric pricing drivers."""
    preferred = [
        ("tfidf_ridge_oof", "TF-IDF OOF Text Price Signal (log1p)"),
        ("accommodates", "Guest Capacity (accommodates)"),
        ("dist_manhattan_min_km", "Distance to Manhattan Core (km)"),
        ("minimum_nights", "Minimum Stay Requirement (nights)"),
    ]
    cat_set = set(cat_cols)
    selected: list[tuple[str, str]] = [
        (col, title) for col, title in preferred if col in X_holdout.columns and col not in cat_set
    ]
    if len(selected) < 4:
        mean_abs = np.mean(np.abs(shap_values), axis=0)
        for idx in np.argsort(mean_abs)[::-1]:
            cname = X_holdout.columns[int(idx)]
            if cname not in cat_set and cname not in {c for c, _ in selected}:
                selected.append((cname, cname))
            if len(selected) == 4:
                break

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2))
    for ax, (col, title) in zip(axes.flat, selected):
        col_idx = X_holdout.columns.get_loc(col)
        x_vals = pd.to_numeric(X_holdout[col], errors="coerce").to_numpy(dtype=float)
        y_shap = shap_values[:, int(col_idx)]
        valid = np.isfinite(x_vals) & np.isfinite(y_shap)
        x_v, y_v = x_vals[valid], y_shap[valid]

        # Clip extreme x display at p99 for readability on skewed features like minimum_nights
        hi_x = float(np.percentile(x_v, 99)) if col == "minimum_nights" else float(np.max(x_v))
        mask = x_v <= hi_x
        ax.scatter(x_v[mask], y_v[mask], s=9, alpha=0.30, color="#2b6cb0", edgecolors="none")
        ax.axhline(0.0, color="k", ls="--", lw=1.0)
        if col == "minimum_nights":
            ax.axvline(30.0, color="#c53030", ls=":", lw=1.4, label="NYC 30-day Local Law 18")
            ax.legend(fontsize=8.5, loc="upper right")
        ax.set_xlabel(title)
        ax.set_ylabel(f"SHAP value for {col}")
        ax.set_title(title)

    fig.suptitle(
        "CatBoost TreeSHAP Dependence — Non-Linear Pricing Effects on Holdout",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_error_segments(
    error_analysis: dict[str, Any],
    output_path: Path,
) -> None:
    """Plot segmented holdout errors by price band, borough, and room type."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))

    # 1. By Price Segment (RMSLE & MAPE)
    ax = axes[0]
    seg_df = pd.DataFrame(error_analysis["by_price_segment"])
    short_labels = {
        "<$100": "<$100",
        "$100-250": "$100–250",
        "$250-500": "$250–500",
        "$500-1000": "$500–1k",
        "$1000-2000": "$1k–2k",
        ">$2000": ">$2k",
    }
    x = np.arange(len(seg_df))
    bars = ax.bar(x, seg_df["mape"], color="#2b6cb0", alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            f"{short_labels.get(r['segment'], r['segment'])}\n(n={r['count']})"
            for _, r in seg_df.iterrows()
        ],
        fontsize=8.0,
    )
    ax.set_ylabel("MAPE (%)")
    ax.set_title("Error by Price Segment")
    for bar, (_, r) in zip(bars, seg_df.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.0,
            f"{r['mape']:.0f}%\n({r['rmsle']:.2f})",
            ha="center",
            va="bottom",
            fontsize=7.6,
        )
    ax.set_ylim(0, float(seg_df["mape"].max()) * 1.25)

    # 2. By Borough (MAE & MAPE)
    ax = axes[1]
    bor_df = pd.DataFrame(error_analysis["by_borough"])
    x = np.arange(len(bor_df))
    bars = ax.bar(x, bor_df["mae"], color="#2f855a", alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{r['segment']}\n(n={r['count']})" for _, r in bor_df.iterrows()],
        fontsize=8.3,
    )
    ax.set_ylabel("MAE (USD)")
    ax.set_title("Error by NYC Borough")
    for bar, (_, r) in zip(bars, bor_df.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2.0,
            f"${r['mae']:.0f}\n({r['mape']:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )
    ax.set_ylim(0, float(bor_df["mae"].max()) * 1.25)

    # 3. By Room Type + Description Length (RMSLE)
    ax = axes[2]
    rt_df = pd.DataFrame(error_analysis["by_room_type"])
    desc_df = pd.DataFrame(error_analysis["by_description_length"])
    combined = pd.concat([rt_df, desc_df], ignore_index=True)
    y_pos = np.arange(len(combined))
    bar_colors = ["#dd6b20"] * len(rt_df) + ["#805ad5"] * len(desc_df)
    ax.barh(y_pos, combined["rmsle"], color=bar_colors, alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [f"{r['segment']} (n={r['count']})" for _, r in combined.iterrows()],
        fontsize=8.5,
    )
    ax.invert_yaxis()
    ax.set_xlabel("RMSLE")
    ax.set_title("Error by Room Type (Orange) & Text Length (Purple)")
    for i, (_, r) in enumerate(combined.iterrows()):
        ax.text(
            r["rmsle"] + 0.01,
            i,
            f"{r['rmsle']:.3f} ({r['mape']:.1f}%)",
            va="center",
            fontsize=8.0,
        )
    ax.set_xlim(0, float(combined["rmsle"].max()) * 1.38)

    fig.suptitle(
        "Holdout Error Analysis — Performance Breakdown by Segment",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def run_analysis_stage(
    data_path: Path = DATA_RAW_PATH,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Execute Task 5.1: error analysis, native TreeSHAP, and all 5 figures."""
    metrics = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))
    ols_diag = json.loads((results_dir / "ols_diagnostics.json").read_text(encoding="utf-8"))
    leakage_path = results_dir / "leakage_check.json"
    leakage = json.loads(leakage_path.read_text(encoding="utf-8")) if leakage_path.exists() else None

    pred_path = results_dir / "holdout_predictions.parquet"
    pred_df = pd.read_parquet(pred_path)

    error_analysis = save_error_analysis(
        pred_path=pred_path,
        output_path=results_dir / "error_analysis.json",
    )
    shap_out = run_holdout_shap_analysis(
        data_path=data_path,
        results_dir=results_dir,
    )

    # Persist top-20 SHAP importance inside error_analysis.json for easy reference
    error_analysis["top_20_shap_features"] = shap_out["top_features"]
    (results_dir / "error_analysis.json").write_text(
        json.dumps(error_analysis, indent=2) + "\n",
        encoding="utf-8",
    )

    plot_ablation(metrics, leakage, figures_dir / "ablation.png")
    plot_residuals(shap_out["dev_df"], pred_df, ols_diag, figures_dir / "residuals.png")
    plot_shap_summary(
        shap_out["shap_values"],
        shap_out["X_holdout"],
        shap_out["cat_cols"],
        figures_dir / "shap_summary.png",
    )
    plot_shap_dependence(
        shap_out["shap_values"],
        shap_out["X_holdout"],
        shap_out["cat_cols"],
        figures_dir / "shap_dependence.png",
    )
    plot_error_segments(error_analysis, figures_dir / "error_segments.png")

    return {
        "model_name": shap_out["model_name"],
        "top_features": shap_out["top_features"],
        "error_analysis": error_analysis,
        "figures": [
            str(figures_dir / "ablation.png"),
            str(figures_dir / "residuals.png"),
            str(figures_dir / "shap_summary.png"),
            str(figures_dir / "shap_dependence.png"),
            str(figures_dir / "error_segments.png"),
        ],
    }


if __name__ == "__main__":
    out = run_analysis_stage()
    print(f"=== Analysis complete for {out['model_name']} ===")
    print("\nTop 10 TreeSHAP features (holdout):")
    for item in out["top_features"][:10]:
        print(
            f"  {item['feature']:30s} mean|SHAP|={item['mean_abs_shap']:.4f} "
            f"(~{item['approx_pct_impact']:.1f}% price impact)"
        )
    print("\nHoldout error by price segment:")
    for seg in out["error_analysis"]["by_price_segment"]:
        print(
            f"  {seg['segment']:12s} n={seg['count']:4d} | "
            f"RMSLE={seg['rmsle']:.3f}, MAE=${seg['mae']:7.1f}, "
            f"MAPE={seg['mape']:5.1f}%, bias={seg['mean_log_bias']:+.3f}"
        )
    print("\nSaved figures:")
    for fig_path in out["figures"]:
        print(f"  - {fig_path}")
