"""Unified CLI entrypoint for the airbnb-pricing pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from airbnb_pricing.analysis.plots import run_analysis_stage
from airbnb_pricing.config import (
    DATA_RAW_PATH,
    EMBEDDING_CACHE_PATH,
    FIGURES_DIR,
    RESULTS_DIR,
)
from airbnb_pricing.data import load_and_clean_listings
from airbnb_pricing.features.embeddings import extract_or_load_embeddings
from airbnb_pricing.models.catboost_model import (
    run_catboost_embeddings_stage,
    run_catboost_tabular_stage,
    run_catboost_tfidf_stage,
)
from airbnb_pricing.models.linear import run_linear_stage


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="airbnb-pricing",
        description="Leakage-free Airbnb NYC nightly price prediction pipeline.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_emb = subparsers.add_parser(
        "extract-embeddings",
        help="Extract and cache frozen BGE-small-en-v1.5 embeddings to data/processed/.",
    )
    p_emb.add_argument("--data", type=Path, default=DATA_RAW_PATH)
    p_emb.add_argument("--cache", type=Path, default=EMBEDDING_CACHE_PATH)
    p_emb.add_argument("--force", action="store_true")

    p_all = subparsers.add_parser(
        "run-all",
        help="Run linear baselines, CatBoost ablation, host leakage check, NLP ablation, and analysis.",
    )
    p_all.add_argument("--data", type=Path, default=DATA_RAW_PATH)
    p_all.add_argument("--cache", type=Path, default=EMBEDDING_CACHE_PATH)
    p_all.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    p_all.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)

    p_ana = subparsers.add_parser(
        "analyze",
        help="Compute native TreeSHAP, segmented error analysis, and all figures.",
    )
    p_ana.add_argument("--data", type=Path, default=DATA_RAW_PATH)
    p_ana.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    p_ana.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "extract-embeddings":
        df = load_and_clean_listings(args.data)
        ids, emb = extract_or_load_embeddings(
            df,
            cache_path=args.cache,
            force_recompute=args.force,
        )
        print(f"Cached {len(ids)} embeddings with shape {emb.shape} at {args.cache}")
    elif args.command == "run-all":
        print("[1/5] Running OLS diagnostics & linear baselines...")
        run_linear_stage(data_path=args.data, results_dir=args.results_dir)
        print("[2/5] Running CatBoost tabular, geo/amenities & host leakage check...")
        run_catboost_tabular_stage(data_path=args.data, results_dir=args.results_dir)
        print("[3/5] Running CatBoost + fold-local TF-IDF...")
        run_catboost_tfidf_stage(data_path=args.data, results_dir=args.results_dir)
        print("[4/5] Running CatBoost + frozen BGE-small & combined NLP ablation...")
        run_catboost_embeddings_stage(
            data_path=args.data,
            cache_path=args.cache,
            results_dir=args.results_dir,
        )
        print("[5/5] Running TreeSHAP, segmented error analysis & figure generation...")
        out = run_analysis_stage(
            data_path=args.data,
            results_dir=args.results_dir,
            figures_dir=args.figures_dir,
        )
        print(f"Pipeline complete. Best CV model: {out['model_name']}")
    elif args.command == "analyze":
        out = run_analysis_stage(
            data_path=args.data,
            results_dir=args.results_dir,
            figures_dir=args.figures_dir,
        )
        print(f"Analysis complete for {out['model_name']}. Saved {len(out['figures'])} figures.")


if __name__ == "__main__":
    main()
