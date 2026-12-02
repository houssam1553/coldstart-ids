"""The embedding every geometry-based selector works in.

Fitted on the unlabelled pool only (that is legitimate: in deployment the analyst
has all of this traffic before labelling anything). Never fitted on test data.

  NaN  -> pool median
  x    -> sign(x) * log1p(|x|)     NetFlow counters span 8+ orders of magnitude;
                                   without this, k-means = "cluster by IN_BYTES"
  z-score per feature (constant features get scale 1)
  optional PCA (pca_dims) to speed up kNN on wide schemas
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SelectorSpace:
    median: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    log1p: bool = True
    pca_components: np.ndarray | None = None
    pca_mean: np.ndarray | None = None

    @classmethod
    def fit(cls, X: np.ndarray, log1p: bool = True, pca_dims: int | None = None, seed: int = 0):
        X = np.asarray(X, dtype=np.float64)
        med = np.nanmedian(X, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        T = _transform_raw(X, med, log1p)
        mu, sd = T.mean(0), T.std(0)
        sd[sd < 1e-12] = 1.0
        sp = cls(med, mu, sd, log1p)
        if pca_dims:
            from sklearn.decomposition import PCA

            Z = (T - mu) / sd
            pca = PCA(n_components=min(pca_dims, Z.shape[1]), random_state=seed).fit(Z)
            sp.pca_components, sp.pca_mean = pca.components_, pca.mean_
        return sp

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = (_transform_raw(np.asarray(X, dtype=np.float64), self.median, self.log1p) - self.mean) / self.scale
        if self.pca_components is not None:
            Z = (Z - self.pca_mean) @ self.pca_components.T
        return Z.astype(np.float32)


def _transform_raw(X, med, log1p):
    X = np.where(np.isnan(X), med, X)
    return np.sign(X) * np.log1p(np.abs(X)) if log1p else X


def sq_dists_to(Z: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance from every row of Z to one point c."""
    d = Z - c
    return np.einsum("ij,ij->i", d, d)
