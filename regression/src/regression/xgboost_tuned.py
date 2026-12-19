"""Expanded XGBoost search: square error + early stopping, tuned with Optuna.

The original `xgboost.py` grid only tries 32 fixed combinations; its best point sat on
the edge of every range (300 trees, depth 8, learning rate 0.1). This module replaces
that grid with an Optuna search over a much wider space and lets early stopping decide
how many trees each candidate needs.

Train: python main.py train xgboost_tuned
"""
import json
import time

import numpy as np
import optuna
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from xgboost import XGBRegressor

from src.config import ART, CV_FOLDS, OUT, SEED
from src.data.dataset import split
from src.features.engineering import INPUTS
from src.preprocessing.pipeline import pipeline
from src.tuning.train import SCORING, test_scores

NAME = "xgboost_tuned"
N_TRIALS = 30
EARLY_STOPPING_ROUNDS = 50
MAX_TREES = 2000


class EarlyStoppingXGBRegressor(RegressorMixin, BaseEstimator):
    """XGBoost that keeps a slice of its own training rows for early stopping.

    train.py / cross_validate only hand `fit` a training fold, so this wrapper splits a
    small validation set out of that fold. It stays a normal scikit-learn estimator and
    predicts with the best iteration, not the last one.
    """

    def __init__(self, n_estimators=MAX_TREES, learning_rate=0.05, max_depth=8,
                 min_child_weight=1, subsample=0.8, colsample_bytree=0.8,
                 colsample_bylevel=1.0, reg_alpha=0.0, reg_lambda=1.0, gamma=0.0,
                 max_bin=256, early_stopping_rounds=EARLY_STOPPING_ROUNDS,
                 validation_fraction=0.1, random_state=SEED, n_jobs=-1):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.colsample_bylevel = colsample_bylevel
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.max_bin = max_bin
        self.early_stopping_rounds = early_stopping_rounds
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _fit(self, X, y, eval_set=None):
        params = dict(
            objective="reg:squarederror", tree_method="hist", eval_metric="mae",
            n_estimators=self.n_estimators, learning_rate=self.learning_rate,
            max_depth=self.max_depth, min_child_weight=self.min_child_weight,
            subsample=self.subsample, colsample_bytree=self.colsample_bytree,
            colsample_bylevel=self.colsample_bylevel, reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda, gamma=self.gamma, max_bin=self.max_bin,
            random_state=self.random_state, n_jobs=self.n_jobs,
        )
        if eval_set is not None:
            params["early_stopping_rounds"] = self.early_stopping_rounds
        self.model_ = XGBRegressor(**params)
        self.model_.fit(X, y, eval_set=eval_set, verbose=False)
        self.n_features_in_ = X.shape[1]
        return self

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if self.validation_fraction and self.validation_fraction > 0:
            X_train, X_valid, y_train, y_valid = train_test_split(
                X, y, test_size=self.validation_fraction, random_state=self.random_state)
            return self._fit(X_train, y_train, eval_set=[(X_valid, y_valid)])
        return self._fit(X, y)

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        best = getattr(self.model_, "best_iteration", None)
        if best is None:
            return self.model_.predict(X)
        return self.model_.predict(X, iteration_range=(0, best + 1))

    @property
    def feature_importances_(self):
        return self.model_.feature_importances_

    @property
    def best_iteration_(self):
        return int(getattr(self.model_, "best_iteration", self.n_estimators - 1))


def _cv_scores(params, X, y, trial=None):
    """5-fold CV training/validation MAE, RMSE and R2 for one parameter set.

    `train_MAE` is scored on the full training fold after the early-stopping fit. Because
    EarlyStoppingXGBRegressor holds out 10% of that fold to choose the best iteration,
    this includes the inner validation slice; it is a diagnostic, never the selection metric.
    """
    folds = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    maes, rmses, r2s = [], [], []
    train_maes = []
    for fold, (train_idx, valid_idx) in enumerate(folds.split(X)):
        pipe = pipeline(EarlyStoppingXGBRegressor(**params))
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        train_maes.append(mean_absolute_error(y.iloc[train_idx], pipe.predict(X.iloc[train_idx])))
        predicted = pipe.predict(X.iloc[valid_idx])
        maes.append(mean_absolute_error(y.iloc[valid_idx], predicted))
        rmses.append(root_mean_squared_error(y.iloc[valid_idx], predicted))
        r2s.append(r2_score(y.iloc[valid_idx], predicted))
        if trial is not None:
            trial.report(float(np.mean(maes)), fold)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return {"cv_MAE": float(np.mean(maes)), "cv_MAE_std": float(np.std(maes)),
            "train_MAE": float(np.mean(train_maes)), "cv_RMSE": float(np.mean(rmses)),
            "cv_R2": float(np.mean(r2s))}


def _suggest(trial):
    return {
        "n_estimators": MAX_TREES,
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "max_depth": trial.suggest_int("max_depth", 6, 12),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "subsample": trial.suggest_float("subsample", 0.6, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
        "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.7, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 2.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-8, 5.0, log=True),
        "max_bin": trial.suggest_categorical("max_bin", [128, 256, 512]),
    }


def run(n_trials=N_TRIALS):
    """Baseline (current defaults) + an Optuna-tuned early-stopping model, same output schema as train.py."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    train_rows, test_rows = split()
    X, y = train_rows[INPUTS], train_rows.ADR

    start = time.perf_counter()
    baseline_pipe = pipeline(XGBRegressor(random_state=SEED, n_jobs=-1, tree_method="hist"))
    cv = cross_validate(baseline_pipe, X, y, cv=CV_FOLDS, scoring=SCORING, return_train_score=True)
    baseline = {"version": "baseline", "settings": "defaults",
                "cv_MAE": -cv["test_MAE"].mean(), "cv_MAE_std": cv["test_MAE"].std(),
                "train_MAE": -cv["train_MAE"].mean(), "cv_RMSE": -cv["test_RMSE"].mean(),
                "cv_R2": cv["test_R2"].mean(), "seconds": round(time.perf_counter() - start, 1)}
    baseline_pipe.fit(X, y)
    baseline |= test_scores(baseline_pipe, test_rows)

    def objective(trial):
        scores = _cv_scores(_suggest(trial), X, y, trial=trial)
        trial.set_user_attr("scores", scores)
        return scores["cv_MAE"]

    start = time.perf_counter()
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
    )
    study.optimize(objective, n_trials=n_trials)
    seconds = round(time.perf_counter() - start, 1)

    best = dict(study.best_trial.params)
    best["n_estimators"] = MAX_TREES
    best_scores = study.best_trial.user_attrs["scores"]
    tuned_pipe = pipeline(EarlyStoppingXGBRegressor(**best)).fit(X, y)
    tuned = {"version": "tuned", "settings": json.dumps(best, default=str),
             **best_scores, "seconds": seconds}
    tuned |= test_scores(tuned_pipe, test_rows)

    OUT.mkdir(exist_ok=True)
    ART.mkdir(exist_ok=True)
    results = pd.DataFrame([baseline, tuned])
    results.insert(0, "model", NAME)
    results.to_csv(OUT / f"{NAME}_results.csv", index=False)

    rows = []
    for trial in study.trials:
        if trial.state != optuna.trial.TrialState.COMPLETE:
            continue
        rows.append({"settings": json.dumps(trial.params, default=str), **trial.user_attrs["scores"]})
    tried = pd.DataFrame(rows).sort_values("cv_MAE").reset_index(drop=True)
    tried.insert(0, "rank", np.arange(1, len(tried) + 1))
    tried.to_csv(OUT / f"{NAME}_search.csv", index=False)

    import joblib
    joblib.dump(baseline_pipe, ART / f"{NAME}_baseline.joblib", compress=3)
    joblib.dump(tuned_pipe, ART / f"{NAME}_tuned.joblib", compress=3)

    print(results.round(3).to_string(index=False), "\n")
    print(f"Best trial: {study.best_trial.number} of {len(study.trials)} "
          f"(best_iteration in the full refit: {tuned_pipe['model'].best_iteration_})")
    return results
