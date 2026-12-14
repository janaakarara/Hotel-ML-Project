"""Neural Network baseline: two ReLU hidden layers, MAE loss, Adam, early stopping.
Train: python main.py train neural_network

The defaults below reproduce the original baseline exactly. The tuned grid turns on the
options that the target/loss experiment found useful: log-standardized ADR, SmoothL1 with
a threshold matched to the residual scale, dropout, BatchNorm, AdamW weight decay, a
learning-rate scheduler and gradient clipping.
"""
import copy

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import SEED


class NeuralNetworkRegressor(RegressorMixin, BaseEstimator):
    """A small feed-forward network that works inside the project's pipeline and GridSearchCV.
    PyTorch is used because scikit-learn's MLPRegressor cannot train with an MAE loss."""

    def __init__(self, hidden_layer_sizes=(128, 64), activation="relu", loss="mae", optimizer="adam",
                 learning_rate=0.001, batch_size=256, max_epochs=150, patience=15,
                 validation_fraction=0.1, target_transform="raw", beta=0.1, dropout=0.0,
                 batchnorm=False, weight_decay=0.0, scheduler=False, grad_clip=0.0,
                 random_state=SEED):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.loss = loss
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.target_transform = target_transform
        self.beta = beta
        self.dropout = dropout
        self.batchnorm = batchnorm
        self.weight_decay = weight_decay
        self.scheduler = scheduler
        self.grad_clip = grad_clip
        self.random_state = random_state

    def _network(self, n_features):
        """Input -> hidden layers -> one price, with the chosen activation, normalization and dropout."""
        activations = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid, "gelu": nn.GELU}
        layers, previous = [], n_features
        for size in self.hidden_layer_sizes:
            layers.append(nn.Linear(previous, size))
            if self.batchnorm:
                layers.append(nn.BatchNorm1d(size))
            layers.append(activations[self.activation]())
            if self.dropout:
                layers.append(nn.Dropout(self.dropout))
            previous = size
        return nn.Sequential(*layers, nn.Linear(previous, 1))

    def _fit_target(self, y):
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

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(-1)

        # A slice of the training rows watches for overfitting; training stops when it stops improving.
        X_train, X_valid, y_train, y_valid = train_test_split(
            X, y, test_size=self.validation_fraction, random_state=self.random_state)
        y_train_t = self._fit_target(y_train).astype(np.float32)
        y_valid_t = self._transform_target(y_valid).astype(np.float32)

        generator = torch.Generator().manual_seed(self.random_state)
        train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train_t)),
                                  batch_size=self.batch_size, shuffle=True, generator=generator,
                                  drop_last=self.batchnorm and len(X_train) > self.batch_size)
        valid = (torch.from_numpy(X_valid), torch.from_numpy(y_valid_t))

        self.model_ = self._network(X.shape[1])
        self.n_features_in_ = X.shape[1]
        if self.loss == "mae":
            criterion = nn.L1Loss()
        elif self.loss == "smooth_l1":
            criterion = nn.SmoothL1Loss(beta=self.beta)
        elif self.loss == "huber":
            criterion = nn.HuberLoss(delta=self.beta)
        else:
            criterion = nn.MSELoss()
        optimizer_class = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}[self.optimizer]
        optimizer = optimizer_class(self.model_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)
                     if self.scheduler else None)

        best_loss, best_weights, waited = float("inf"), None, 0
        for _ in range(self.max_epochs):
            self.model_.train()
            for rows, prices in train_loader:
                optimizer.zero_grad()
                loss = criterion(self.model_(rows).squeeze(1), prices)
                loss.backward()
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model_.parameters(), self.grad_clip)
                optimizer.step()

            self.model_.eval()
            with torch.no_grad():
                valid_loss = criterion(self.model_(valid[0]).squeeze(1), valid[1]).item()
            if scheduler is not None:
                scheduler.step(valid_loss)
            if valid_loss < best_loss:
                best_loss, best_weights, waited = valid_loss, copy.deepcopy(self.model_.state_dict()), 0
            else:
                waited += 1
                if waited >= self.patience:
                    break
        if best_weights is not None:
            self.model_.load_state_dict(best_weights)
        return self

    def predict(self, X):
        X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.model_.eval()
        with torch.no_grad():
            predicted = self.model_(X).squeeze(1).numpy()
        return self._inverse_target(predicted)

    @property
    def feature_importances_(self):
        """A rough importance for compare.py: how strongly each input feeds the first hidden layer."""
        first = next(layer for layer in self.model_ if isinstance(layer, nn.Linear))
        return first.weight.detach().abs().mean(dim=0).cpu().numpy()


MODEL = NeuralNetworkRegressor()

# Tuned: the options supported by the model, with the two target/loss choices fixed to the
# experiment winners (log-standardized ADR, SmoothL1 beta=0.1). The baseline above is untouched.
GRID = {
    "hidden_layer_sizes": [(256, 128), (256, 128, 64)],
    "dropout": [0.1, 0.2],
    "weight_decay": [1e-4],
    "batchnorm": [True],
    "target_transform": ["log_standard"],
    "loss": ["smooth_l1"],
    "beta": [0.1],
}
