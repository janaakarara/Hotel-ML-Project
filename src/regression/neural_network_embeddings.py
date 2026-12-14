"""Embedding neural network: log-standardized ADR, SmoothL1 loss and regularization.

The plain `NeuralNetworkRegressor` sees ~159 one-hot columns. This model instead gives the
9 categorical columns to their own `nn.Embedding` tables and keeps the numeric columns on
a scaled MLP branch. It reuses the custom `EmbeddingPreprocessor` (new file), so the
shared preprocessing pipeline is not touched.

Tuning only touches the *tuned* version: the baseline below is a plain embedding MLP
(raw ADR, L1, no dropout/normalization/weight decay). The tuned model adds
log-standardized target + SmoothL1 (beta matched to the residual scale), dropout,
BatchNorm, AdamW weight decay, a learning-rate scheduler and gradient clipping.

Train: python main.py train neural_network_embeddings
"""
import copy
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import RandomizedSearchCV, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import ART, CV_FOLDS, OUT, SEED
from src.data.dataset import split
from src.features.engineering import CATEGORICAL, EXTRA, INPUTS, NUMERIC, add_features
from src.preprocessing.embeddings import EmbeddingPreprocessor
from src.tuning.train import SCORING, test_scores

NAME = "neural_network_embeddings"


class _EmbeddingMLP(nn.Module):
    """One embedding per categorical column, concatenated with the numeric columns, then an MLP."""

    def __init__(self, n_numeric, cardinalities, hidden, activation, dropout, batchnorm):
        super().__init__()
        activations = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}
        self.embeddings = nn.ModuleList()
        embedding_width = 0
        for cardinality in cardinalities:
            dim = min(16, max(2, (int(cardinality) + 1) // 2))
            self.embeddings.append(nn.Embedding(int(cardinality), dim))
            embedding_width += dim

        layers, previous = [], n_numeric + embedding_width
        for size in hidden:
            layers.append(nn.Linear(previous, size))
            if batchnorm:
                layers.append(nn.BatchNorm1d(size))
            layers.append(activations[activation]())
            if dropout:
                layers.append(nn.Dropout(dropout))
            previous = size
        layers.append(nn.Linear(previous, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, numeric, categorical):
        if categorical is not None and len(self.embeddings):
            parts = [numeric] + [embedding(categorical[:, i]) for i, embedding in enumerate(self.embeddings)]
            inputs = torch.cat(parts, dim=1)
        else:
            inputs = numeric
        return self.mlp(inputs).squeeze(1)


class EmbeddingNeuralNetworkRegressor(RegressorMixin, BaseEstimator):
    """PyTorch MLP with categorical embeddings. Works inside a scikit-learn pipeline/GridSearchCV."""

    def __init__(self, hidden_layer_sizes=(256, 128), activation="relu", loss="smooth_l1",
                 beta=0.1, target_transform="log_standard", learning_rate=0.001, batch_size=512,
                 max_epochs=150, patience=15, validation_fraction=0.1, weight_decay=1e-4,
                 dropout=0.1, batchnorm=True, optimizer="adamw", scheduler=True, grad_clip=5.0,
                 n_numeric=None, n_categorical=None, random_state=SEED):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.loss = loss
        self.beta = beta
        self.target_transform = target_transform
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.batchnorm = batchnorm
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.grad_clip = grad_clip
        self.n_numeric = n_numeric
        self.n_categorical = n_categorical
        self.random_state = random_state

    # --- target scaling -------------------------------------------------------
    def _fit_target(self, y):
        y = np.asarray(y, dtype=float).reshape(-1)
        if self.target_transform == "standard":
            self.target_scaler_ = StandardScaler().fit(y.reshape(-1, 1))
            return self.target_scaler_.transform(y.reshape(-1, 1)).ravel()
        if self.target_transform == "log":
            return np.log1p(y)
        if self.target_transform == "log_standard":
            logged = np.log1p(y).reshape(-1, 1)
            self.target_scaler_ = StandardScaler().fit(logged)
            return self.target_scaler_.transform(logged).ravel()
        return y

    def _transform_target(self, y):
        y = np.asarray(y, dtype=float).reshape(-1)
        if self.target_transform == "standard":
            return self.target_scaler_.transform(y.reshape(-1, 1)).ravel()
        if self.target_transform == "log":
            return np.log1p(y)
        if self.target_transform == "log_standard":
            return self.target_scaler_.transform(np.log1p(y).reshape(-1, 1)).ravel()
        return y

    def _inverse_target(self, transformed):
        if self.target_transform == "standard":
            return self.target_scaler_.inverse_transform(transformed.reshape(-1, 1)).ravel()
        if self.target_transform == "log":
            return np.expm1(np.clip(transformed, -50, 50))
        if self.target_transform == "log_standard":
            logged = self.target_scaler_.inverse_transform(transformed.reshape(-1, 1)).ravel()
            return np.expm1(np.clip(logged, -50, 50))
        return transformed

    # --- loss / split helpers -------------------------------------------------
    def _criterion(self):
        if self.loss == "mae":
            return nn.L1Loss()
        if self.loss == "smooth_l1":
            return nn.SmoothL1Loss(beta=self.beta)
        if self.loss == "huber":
            return nn.HuberLoss(delta=self.beta)
        if self.loss == "mse":
            return nn.MSELoss()
        raise ValueError(f"unknown loss {self.loss!r}")

    def _split(self, array, categorical):
        if categorical:
            numeric, codes = array[:, :self.n_numeric_], array[:, self.n_numeric_:].astype(np.int64)
            return numeric, codes
        return array, None

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        rng = np.random.default_rng(self.random_state)

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).ravel()
        self.n_numeric_ = self.n_numeric if self.n_numeric is not None else len(NUMERIC + EXTRA)
        n_categorical = self.n_categorical if self.n_categorical is not None else len(CATEGORICAL)
        use_embeddings = X.shape[1] == self.n_numeric_ + n_categorical
        self.uses_embeddings_ = bool(use_embeddings)

        numeric, codes = self._split(X, use_embeddings)
        self.numeric_dim_ = numeric.shape[1]
        cardinalities = (codes.max(axis=0) + 1).astype(int).tolist() if use_embeddings else []

        y_transformed = self._fit_target(y).astype(np.float32)
        indices = np.arange(len(numeric))
        train_idx, valid_idx = train_test_split(
            indices, test_size=self.validation_fraction, random_state=self.random_state)

        generator = torch.Generator().manual_seed(self.random_state)
        numeric_tensor = torch.from_numpy(numeric)
        codes_tensor = torch.from_numpy(codes) if use_embeddings else None
        y_tensor = torch.from_numpy(y_transformed)

        if use_embeddings:
            dataset = TensorDataset(numeric_tensor[train_idx], codes_tensor[train_idx], y_tensor[train_idx])
        else:
            dataset = TensorDataset(numeric_tensor[train_idx], y_tensor[train_idx])
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=generator,
                            drop_last=self.batchnorm and len(train_idx) > self.batch_size)

        valid_numeric = numeric_tensor[valid_idx]
        valid_codes = codes_tensor[valid_idx] if use_embeddings else None
        valid_y = y_tensor[valid_idx]

        self.model_ = _EmbeddingMLP(self.numeric_dim_, cardinalities, self.hidden_layer_sizes,
                                    self.activation, self.dropout, self.batchnorm)
        criterion = self._criterion()
        optimizer_class = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[self.optimizer]
        optimizer = optimizer_class(self.model_.parameters(), lr=self.learning_rate,
                                    weight_decay=self.weight_decay)
        scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)
                     if self.scheduler else None)

        best_loss, best_weights, waited, best_epoch = float("inf"), None, 0, 0
        for epoch in range(1, self.max_epochs + 1):
            self.model_.train()
            for batch in loader:
                optimizer.zero_grad()
                if use_embeddings:
                    rows, batch_codes, prices = batch
                    predicted = self.model_(rows, batch_codes)
                else:
                    rows, prices = batch
                    predicted = self.model_(rows, None)
                loss = criterion(predicted, prices)
                loss.backward()
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model_.parameters(), self.grad_clip)
                optimizer.step()

            self.model_.eval()
            with torch.no_grad():
                valid_loss = criterion(self.model_(valid_numeric, valid_codes), valid_y).item()
            if scheduler is not None:
                scheduler.step(valid_loss)
            if valid_loss < best_loss - 1e-5:
                best_loss, best_epoch = valid_loss, epoch
                best_weights = copy.deepcopy(self.model_.state_dict())
                waited = 0
            else:
                waited += 1
                if waited >= self.patience:
                    break

        if best_weights is not None:
            self.model_.load_state_dict(best_weights)
        self.best_epoch_ = best_epoch
        self.best_valid_loss_ = best_loss
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        numeric, codes = self._split(X, self.uses_embeddings_)
        numeric = torch.from_numpy(numeric)
        codes = torch.from_numpy(codes) if self.uses_embeddings_ else None
        self.model_.eval()
        with torch.no_grad():
            transformed = self.model_(numeric, codes).cpu().numpy()
        return self._inverse_target(transformed)

    @property
    def feature_importances_(self):
        first = next(layer for layer in self.model_.mlp if isinstance(layer, nn.Linear))
        node_importance = first.weight.detach().abs().mean(dim=0).cpu().numpy()
        if not self.uses_embeddings_:
            return node_importance
        numeric = node_importance[:self.n_numeric_]
        categorical, cursor = [], self.n_numeric_
        for embedding in self.model_.embeddings:
            width = embedding.embedding_dim
            categorical.append(float(node_importance[cursor:cursor + width].mean()))
            cursor += width
        return np.concatenate([numeric, np.asarray(categorical)])


def embedding_pipeline(model):
    """Extra features -> embedding preprocessing -> the network. Fitted inside each CV fold."""
    return Pipeline([("features", FunctionTransformer(add_features)),
                     ("prep", EmbeddingPreprocessor()),
                     ("model", model)])


# Baseline: plain embedding MLP, raw ADR, L1, no regularization.
BASELINE_MODEL = EmbeddingNeuralNetworkRegressor(
    hidden_layer_sizes=(128, 64), target_transform="raw", loss="mae",
    dropout=0.0, batchnorm=False, weight_decay=0.0, optimizer="adam", scheduler=False, grad_clip=0.0,
)
MODEL = EmbeddingNeuralNetworkRegressor()

# Tuned options: target + loss are fixed to the fair-comparison winners, regularization is searched.
SEARCH = {
    "model__hidden_layer_sizes": [(256, 128), (256, 128, 64)],
    "model__dropout": [0.1, 0.2],
    "model__weight_decay": [1e-4, 1e-3],
    "model__batchnorm": [True],
    "model__learning_rate": [0.001],
    "model__batch_size": [512],
    "model__target_transform": ["log_standard"],
    "model__loss": ["smooth_l1"],
    "model__beta": [0.1],
}


def run(n_iter=4):
    """Baseline (plain embedding MLP) + regularized tuned model, saved like train.py does."""
    train_rows, test_rows = split()
    X, y = train_rows[INPUTS], train_rows.ADR

    start = time.perf_counter()
    baseline_pipe = embedding_pipeline(BASELINE_MODEL)
    cv = cross_validate(baseline_pipe, X, y, cv=CV_FOLDS, scoring=SCORING, return_train_score=True)
    baseline = {"version": "baseline", "settings": "plain embedding MLP, raw target, L1",
                "cv_MAE": -cv["test_MAE"].mean(), "cv_MAE_std": cv["test_MAE"].std(),
                "train_MAE": -cv["train_MAE"].mean(), "cv_RMSE": -cv["test_RMSE"].mean(),
                "cv_R2": cv["test_R2"].mean(), "seconds": round(time.perf_counter() - start, 1)}
    baseline_pipe.fit(X, y)
    baseline |= test_scores(baseline_pipe, test_rows)

    start = time.perf_counter()
    search = RandomizedSearchCV(
        embedding_pipeline(EmbeddingNeuralNetworkRegressor()), SEARCH, n_iter=n_iter,
        cv=CV_FOLDS, scoring=SCORING, refit="MAE", return_train_score=True,
        random_state=SEED, n_jobs=1,
    ).fit(X, y)
    seconds = round(time.perf_counter() - start, 1)

    found = pd.DataFrame(search.cv_results_)
    tried = pd.DataFrame({"settings": found.params.astype(str).str.replace("model__", ""),
                          "cv_MAE": -found.mean_test_MAE, "cv_MAE_std": found.std_test_MAE,
                          "train_MAE": -found.mean_train_MAE, "cv_RMSE": -found.mean_test_RMSE,
                          "cv_R2": found.mean_test_R2, "rank": found.rank_test_MAE})
    best = tried.loc[search.best_index_].drop("rank")
    tuned = {"version": "tuned", **best, "seconds": seconds, **test_scores(search, test_rows)}

    OUT.mkdir(exist_ok=True)
    ART.mkdir(exist_ok=True)
    results = pd.DataFrame([baseline, tuned])
    results.insert(0, "model", NAME)
    results.to_csv(OUT / f"{NAME}_results.csv", index=False)
    tried.to_csv(OUT / f"{NAME}_search.csv", index=False)
    joblib.dump(baseline_pipe, ART / f"{NAME}_baseline.joblib", compress=3)
    joblib.dump(search.best_estimator_, ART / f"{NAME}_tuned.joblib", compress=3)
    print(results.round(3).to_string(index=False), "\n")
    return results
