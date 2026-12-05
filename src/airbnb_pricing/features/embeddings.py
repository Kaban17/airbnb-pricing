"""Frozen PyTorch dense text embeddings (BGE-small) and fold-local nested OOF features."""

from __future__ import annotations

import gc
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from airbnb_pricing.config import (
    EMBEDDING_CACHE_PATH,
    EMBEDDING_MODEL_NAME,
    N_SPLITS,
    RANDOM_STATE,
)
from airbnb_pricing.splits import iter_cv_splits


def _select_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def extract_bge_embeddings(
    df: pd.DataFrame,
    model_name: str = EMBEDDING_MODEL_NAME,
    text_col: str = "text_full",
    id_col: str = "id",
    batch_size: int = 64,
    max_length: int = 256,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode listing text with a frozen HuggingFace encoder using CLS pooling + L2 norm.

    Runs in `torch.inference_mode()` with `fp16` on MPS/CUDA (or `fp32` on CPU)
    and explicitly releases accelerator memory before returning.
    """
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    target_device = device or _select_device()
    use_fp16 = target_device in ("mps", "cuda")

    ids = df[id_col].to_numpy(dtype=np.int64)
    texts = df[text_col].fillna("").astype(str).tolist()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    if use_fp16:
        model = model.to(device=target_device, dtype=torch.float16)
    else:
        model = model.to(device=target_device)

    chunks: list[np.ndarray] = []
    encoded = None
    outputs = None
    cls_emb = None
    try:
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch_texts = texts[start : start + batch_size]
                encoded = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(target_device) for k, v in encoded.items()}
                outputs = model(**encoded)
                # BGE models use CLS token pooling followed by L2 normalization
                cls_emb = outputs.last_hidden_state[:, 0].float()
                cls_emb = F.normalize(cls_emb, p=2, dim=1)
                chunks.append(cls_emb.cpu().numpy().astype(np.float32))
    finally:
        # Explicitly release batch tensors, model & accelerator memory (8 GB unified RAM)
        del encoded, outputs, cls_emb, model, tokenizer
        if target_device == "mps":
            torch.mps.empty_cache()
        elif target_device == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    embeddings = (
        np.vstack(chunks) if chunks else np.empty((0, 0), dtype=np.float32)
    )
    return ids, embeddings


def save_embeddings_cache(
    cache_path: Path,
    ids: np.ndarray,
    embeddings: np.ndarray,
) -> None:
    """Persist listing IDs and float32 embeddings to a compressed `.npz` file."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        ids=np.asarray(ids, dtype=np.int64),
        embeddings=np.asarray(embeddings, dtype=np.float32),
    )


def load_embeddings_cache(cache_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load listing IDs and float32 embeddings from a `.npz` cache file."""
    with np.load(cache_path) as data:
        ids = data["ids"].astype(np.int64)
        embeddings = data["embeddings"].astype(np.float32)
    return ids, embeddings


def extract_or_load_embeddings(
    df: pd.DataFrame,
    cache_path: Path = EMBEDDING_CACHE_PATH,
    model_name: str = EMBEDDING_MODEL_NAME,
    text_col: str = "text_full",
    id_col: str = "id",
    batch_size: int = 64,
    max_length: int = 256,
    force_recompute: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cached embeddings if all listing IDs are present, else compute and cache."""
    required_ids = set(df[id_col].to_numpy(dtype=np.int64).tolist())
    if cache_path.exists() and not force_recompute:
        ids, embeddings = load_embeddings_cache(cache_path)
        if required_ids.issubset(set(ids.tolist())):
            return ids, embeddings

    ids, embeddings = extract_bge_embeddings(
        df,
        model_name=model_name,
        text_col=text_col,
        id_col=id_col,
        batch_size=batch_size,
        max_length=max_length,
    )
    save_embeddings_cache(cache_path, ids, embeddings)
    return ids, embeddings


def align_embeddings(
    df: pd.DataFrame,
    ids: np.ndarray,
    embeddings: np.ndarray,
    id_col: str = "id",
) -> np.ndarray:
    """Align cached embeddings to `df[id_col]` order, raising KeyError on missing IDs."""
    id_to_row = {int(lid): idx for idx, lid in enumerate(ids)}
    target_ids = df[id_col].to_numpy(dtype=np.int64)
    missing = [int(lid) for lid in target_ids if int(lid) not in id_to_row]
    if missing:
        raise KeyError(
            f"{len(missing)} listing IDs missing from embedding cache (first: {missing[:5]})."
        )
    row_indices = [id_to_row[int(lid)] for lid in target_ids]
    return np.asarray(embeddings[row_indices], dtype=np.float32)


class DenseEmbeddingFeatureExtractor:
    """Fold-local dense embedding extractor (nested OOF Ridge + PCA).

    Note: `transform` is intentionally not exposed separately to prevent accidental
    in-sample Ridge predictions on training rows. Always call `fit_transform_pair`.
    """

    def __init__(
        self,
        ids: np.ndarray,
        embeddings: np.ndarray,
        ridge_alpha: float = 100.0,
        n_pca_components: int = 24,
        inner_splits: int = N_SPLITS,
        id_col: str = "id",
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.ids = np.asarray(ids, dtype=np.int64)
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.ridge_alpha = ridge_alpha
        self.n_pca_components = n_pca_components
        self.inner_splits = inner_splits
        self.id_col = id_col
        self.random_state = random_state

    def fit_transform_pair(
        self,
        train_df: pd.DataFrame,
        eval_df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
        """Fit nested OOF Ridge and outer PCA strictly on `train_df` and transform both splits."""
        train_df = train_df.reset_index(drop=True)
        eval_df = eval_df.reset_index(drop=True)

        X_tr_emb = align_embeddings(train_df, self.ids, self.embeddings, id_col=self.id_col)
        X_ev_emb = align_embeddings(eval_df, self.ids, self.embeddings, id_col=self.id_col)
        y_tr_log = np.log1p(train_df["price"].to_numpy(dtype=float))

        # 1. Nested inner StratifiedGroupKFold for leak-free OOF Ridge prediction
        inner_cv = iter_cv_splits(
            train_df,
            n_splits=self.inner_splits,
            random_state=self.random_state,
        )
        oof_pred = np.full(len(train_df), np.nan, dtype=float)
        for in_tr_idx, in_va_idx in inner_cv:
            in_scaler = StandardScaler()
            X_in_tr = in_scaler.fit_transform(X_tr_emb[in_tr_idx])
            X_in_va = in_scaler.transform(X_tr_emb[in_va_idx])

            in_ridge = Ridge(alpha=self.ridge_alpha, random_state=self.random_state)
            in_ridge.fit(X_in_tr, y_tr_log[in_tr_idx])
            oof_pred[in_va_idx] = in_ridge.predict(X_in_va)

        if not np.isfinite(oof_pred).all():
            raise RuntimeError("Nested OOF embedding predictions contain non-finite values.")

        # 2. Outer StandardScaler + Ridge + PCA fitted strictly on outer train_df
        outer_scaler = StandardScaler()
        X_tr_scaled = outer_scaler.fit_transform(X_tr_emb)
        X_ev_scaled = outer_scaler.transform(X_ev_emb)

        outer_ridge = Ridge(alpha=self.ridge_alpha, random_state=self.random_state)
        outer_ridge.fit(X_tr_scaled, y_tr_log)
        ev_ridge_pred = outer_ridge.predict(X_ev_scaled)

        max_pca = max(0, min(X_tr_scaled.shape[0] - 1, X_tr_scaled.shape[1]))
        effective_pca = min(self.n_pca_components, max_pca)

        tr_data: dict[str, np.ndarray] = {"emb_ridge_oof": oof_pred}
        ev_data: dict[str, np.ndarray] = {"emb_ridge_oof": ev_ridge_pred}

        if effective_pca > 0:
            pca = PCA(n_components=effective_pca, random_state=self.random_state)
            tr_pca = pca.fit_transform(X_tr_scaled)
            ev_pca = pca.transform(X_ev_scaled)
            for i in range(effective_pca):
                col = f"emb_pca_{i}"
                tr_data[col] = tr_pca[:, i]
                ev_data[col] = ev_pca[:, i]

        for i in range(effective_pca, self.n_pca_components):
            col = f"emb_pca_{i}"
            tr_data[col] = np.zeros(len(train_df), dtype=float)
            ev_data[col] = np.zeros(len(eval_df), dtype=float)

        return pd.DataFrame(tr_data), pd.DataFrame(ev_data), []


def make_embedding_feature_builder(
    ids: np.ndarray,
    embeddings: np.ndarray,
    ridge_alpha: float = 100.0,
    n_pca_components: int = 24,
    inner_splits: int = N_SPLITS,
    id_col: str = "id",
    random_state: int = RANDOM_STATE,
) -> Callable[[pd.DataFrame, pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame, list[str]]]:
    """Return a fold-local FeatureBuilder callable for dense embedding features."""

    def _build(
        train_df: pd.DataFrame,
        eval_df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
        extractor = DenseEmbeddingFeatureExtractor(
            ids=ids,
            embeddings=embeddings,
            ridge_alpha=ridge_alpha,
            n_pca_components=n_pca_components,
            inner_splits=inner_splits,
            id_col=id_col,
            random_state=random_state,
        )
        return extractor.fit_transform_pair(train_df, eval_df)

    return _build
