"""Import-stable projection for the frozen E5 candidate C feature pipeline."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class FusionProjection(TransformerMixin, BaseEstimator):
    """Exact E5 candidate C embedding projection; leave robust18 unscaled here."""

    def __init__(self, n_components: int = 8):
        self.n_components = n_components

    def fit(self, x: np.ndarray, y: np.ndarray | None = None) -> FusionProjection:
        x = self.check(x)
        if len(x) <= self.n_components:
            raise ValueError("Insufficient PCA training support")
        self.embedding_scaler_ = StandardScaler().fit(x[:, 18:])
        self.pca_ = PCA(self.n_components, svd_solver="full").fit(
            self.embedding_scaler_.transform(x[:, 18:]))
        self.training_samples_ = len(x)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = self.check(x)
        return np.c_[x[:, :18], self.pca_.transform(
            self.embedding_scaler_.transform(x[:, 18:]))]

    @staticmethod
    def check(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != 594 or not np.isfinite(x).all():
            raise ValueError("Expected finite robust18+576 embedding features")
        return x
