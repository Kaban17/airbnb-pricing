"""Leakage-free fold-local TF-IDF text features (nested OOF Ridge + TruncatedSVD)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from airbnb_pricing.config import N_SPLITS, RANDOM_STATE
from airbnb_pricing.splits import iter_cv_splits


class TfidfFeatureExtractor:
    """Fold-local TF-IDF extractor with strictly nested inner-fold OOF Ridge and TruncatedSVD.

    Inside each outer train fold:
    - `tfidf_ridge_oof` is computed via an inner StratifiedGroupKFold (grouped by `host_id`),
      fitting a fresh TfidfVectorizer + Ridge strictly on each `inner_train` split.
      This guarantees zero vocabulary leakage and zero host/target leakage.
    - `tfidf_svd_0..k` are computed from a TruncatedSVD fitted on the outer train TF-IDF matrix.
    - For `eval_df`, both `tfidf_ridge_oof` and `tfidf_svd_*` are produced by models fitted
      solely on `outer_train`.
    """

    def __init__(
        self,
        max_features: int = 20_000,
        min_df: int = 5,
        ngram_range: tuple[int, int] = (1, 2),
        ridge_alpha: float = 3.0,
        n_svd_components: int = 24,
        inner_splits: int = N_SPLITS,
        text_col: str = "text_full",
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.max_features = max_features
        self.min_df = min_df
        self.ngram_range = ngram_range
        self.ridge_alpha = ridge_alpha
        self.n_svd_components = n_svd_components
        self.inner_splits = inner_splits
        self.text_col = text_col
        self.random_state = random_state

        self._vectorizer: TfidfVectorizer | None = None
        self._ridge: Ridge | None = None
        self._svd: TruncatedSVD | None = None
        self._effective_svd: int = 0

    def _make_vectorizer(self) -> TfidfVectorizer:
        return TfidfVectorizer(
            max_features=self.max_features,
            min_df=self.min_df,
            ngram_range=self.ngram_range,
            sublinear_tf=True,
            strip_accents="unicode",
            lowercase=True,
        )

    def _get_texts(self, df: pd.DataFrame) -> list[str]:
        if self.text_col not in df.columns:
            return [""] * len(df)
        return df[self.text_col].fillna("").astype(str).tolist()

    def fit_transform_pair(
        self,
        train_df: pd.DataFrame,
        eval_df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
        """Fit on `train_df` with nested OOF and transform both `train_df` and `eval_df`."""
        train_df = train_df.reset_index(drop=True)
        eval_df = eval_df.reset_index(drop=True)

        tr_texts = self._get_texts(train_df)
        ev_texts = self._get_texts(eval_df)
        y_tr_log = np.log1p(train_df["price"].to_numpy(dtype=float))

        # 1. Nested inner StratifiedGroupKFold for leak-free OOF Ridge text prediction
        inner_cv = iter_cv_splits(
            train_df,
            n_splits=self.inner_splits,
            random_state=self.random_state,
        )
        oof_pred = np.full(len(train_df), np.nan, dtype=float)
        for in_tr_idx, in_va_idx in inner_cv:
            in_vec = self._make_vectorizer()
            try:
                X_in_tr = in_vec.fit_transform([tr_texts[i] for i in in_tr_idx])
                X_in_va = in_vec.transform([tr_texts[i] for i in in_va_idx])
            except ValueError:
                oof_pred[in_va_idx] = float(np.mean(y_tr_log[in_tr_idx]))
                continue

            in_ridge = Ridge(alpha=self.ridge_alpha, random_state=self.random_state)
            in_ridge.fit(X_in_tr, y_tr_log[in_tr_idx])
            oof_pred[in_va_idx] = in_ridge.predict(X_in_va)

        if not np.isfinite(oof_pred).all():
            raise RuntimeError("Nested OOF TF-IDF predictions contain non-finite values.")

        # 2. Outer vectorizer + Ridge + TruncatedSVD fitted strictly on outer train_df
        self._vectorizer = self._make_vectorizer()
        try:
            X_tr_tfidf = self._vectorizer.fit_transform(tr_texts)
            X_ev_tfidf = self._vectorizer.transform(ev_texts)
            has_vocab = True
        except ValueError:
            has_vocab = False

        if has_vocab:
            self._ridge = Ridge(alpha=self.ridge_alpha, random_state=self.random_state)
            self._ridge.fit(X_tr_tfidf, y_tr_log)
            ev_ridge_pred = self._ridge.predict(X_ev_tfidf)

            max_svd = max(0, min(X_tr_tfidf.shape[0] - 1, X_tr_tfidf.shape[1] - 1))
            self._effective_svd = min(self.n_svd_components, max_svd)
        else:
            ev_ridge_pred = np.full(len(eval_df), float(np.mean(y_tr_log)), dtype=float)
            self._effective_svd = 0

        tr_data: dict[str, np.ndarray] = {"tfidf_ridge_oof": oof_pred}
        ev_data: dict[str, np.ndarray] = {"tfidf_ridge_oof": ev_ridge_pred}

        if self._effective_svd > 0:
            self._svd = TruncatedSVD(
                n_components=self._effective_svd,
                random_state=self.random_state,
            )
            tr_svd = self._svd.fit_transform(X_tr_tfidf)
            ev_svd = self._svd.transform(X_ev_tfidf)
            for i in range(self._effective_svd):
                col = f"tfidf_svd_{i}"
                tr_data[col] = tr_svd[:, i]
                ev_data[col] = ev_svd[:, i]

        # Pad remaining SVD columns with zeros so column schema stays invariant across folds
        for i in range(self._effective_svd, self.n_svd_components):
            col = f"tfidf_svd_{i}"
            tr_data[col] = np.zeros(len(train_df), dtype=float)
            ev_data[col] = np.zeros(len(eval_df), dtype=float)

        X_tr_out = pd.DataFrame(tr_data)
        X_ev_out = pd.DataFrame(ev_data)
        return X_tr_out, X_ev_out, []


def make_tfidf_feature_builder(
    max_features: int = 20_000,
    min_df: int = 5,
    ngram_range: tuple[int, int] = (1, 2),
    ridge_alpha: float = 3.0,
    n_svd_components: int = 24,
    inner_splits: int = N_SPLITS,
    text_col: str = "text_full",
    random_state: int = RANDOM_STATE,
) -> Callable[[pd.DataFrame, pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame, list[str]]]:
    """Return a fold-local FeatureBuilder callable for CatBoost experiments."""

    def _build(
        train_df: pd.DataFrame,
        eval_df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
        extractor = TfidfFeatureExtractor(
            max_features=max_features,
            min_df=min_df,
            ngram_range=ngram_range,
            ridge_alpha=ridge_alpha,
            n_svd_components=n_svd_components,
            inner_splits=inner_splits,
            text_col=text_col,
            random_state=random_state,
        )
        return extractor.fit_transform_pair(train_df, eval_df)

    return _build
