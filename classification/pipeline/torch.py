"""GPU-capable KNN classifier (sklearn-compatible), used by the KNN model."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


# GPU KNN classifier (sklearn-compatible)
class TorchKNNClassifier(ClassifierMixin, BaseEstimator):

    def __init__(
        self,
        n_neighbors: int = 5,
        weights: str = "uniform",
        p: float = 2,   #euqlidean
        batch_size: int = 1024,
        device: str | None = None,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.p = p
        self.batch_size = batch_size
        self.device = device

    def _get_device(self) -> torch.device:
        if self.device is not None:
            return torch.device(self.device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _train_tensors(self, dev: torch.device):
        """Copy the training data to the device once and cache it."""
        key = str(dev)
        if key not in self._cache:
            self._cache[key] = (
                torch.from_numpy(self._fit_X).to(dev),
                torch.from_numpy(self._fit_y).to(dev),
            )
        return self._cache[key]

    def __getstate__(self):
        # Never pickle GPU tensors: keep only the numpy training data.
        state = dict(super().__getstate__())
        if "_cache" in state:
            state["_cache"] = {}
        return state

    def fit(self, X, y):
        if self.weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        if self.p < 1:
            raise ValueError("p must be >= 1")
        X, y = check_X_y(X, y, dtype=np.float32)
        if self.n_neighbors > len(X):
            raise ValueError("n_neighbors is larger than the number of training rows")
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.n_features_in_ = X.shape[1]
        self._fit_X = np.ascontiguousarray(X)
        self._fit_y = y_idx.astype(np.int64)
        self._cache = {}
        return self

    @staticmethod
    def _distance_weights(dist: torch.Tensor) -> torch.Tensor:
        # Same rule as sklearn: if a query has an exact match (distance 0),
        # only the exact matches vote; otherwise weight = 1 / distance.
        zero = dist == 0
        any_zero = zero.any(dim=1, keepdim=True)
        inv = 1.0 / dist.clamp_min(torch.finfo(dist.dtype).tiny)
        return torch.where(any_zero, zero.to(dist.dtype), inv)

    def predict_proba(self, X):
        check_is_fitted(self, "classes_")
        X = check_array(X, dtype=np.float32)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {X.shape[1]}"
            )
        dev = self._get_device()
        train_X, train_y = self._train_tensors(dev)
        n_classes = len(self.classes_)
        out = np.empty((len(X), n_classes), dtype=np.float64)

        with torch.no_grad():
            for start in range(0, len(X), self.batch_size):
                q = torch.from_numpy(X[start : start + self.batch_size]).to(dev)
                d = torch.cdist(
                    q, train_X, p=float(self.p),
                    compute_mode="donot_use_mm_for_euclid_dist",
                )
                dist, idx = torch.topk(d, k=self.n_neighbors, dim=1, largest=False)
                labels = train_y[idx]
                if self.weights == "distance":
                    w = self._distance_weights(dist)
                else:
                    w = torch.ones_like(dist)
                votes = torch.zeros(len(q), n_classes, device=dev, dtype=dist.dtype)
                votes.scatter_add_(1, labels, w)
                votes /= votes.sum(dim=1, keepdim=True)
                out[start : start + len(q)] = votes.cpu().numpy()
        return out

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
