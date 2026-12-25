"""Two-stage XGBoost: first predict the price tier, then regress ADR inside the tier.

Motivation from the error breakdown: the single regressor over-predicts cheap bookings and
under-predicts the expensive tail, because one squared-error model regresses towards the
middle. A small classifier splits bookings into low / mid / high price tiers, three
regressors learn each tier, and the final prediction is a probability-weighted mixture of
the three. The mixture keeps the output smooth instead of making hard tier jumps.

Train: python main.py train xgboost_two_stage
"""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from xgboost import XGBClassifier, XGBRegressor

from src.config import SEED


class TwoStageXGBRegressor(RegressorMixin, BaseEstimator):
    """Classifier for the price tier + one XGBoost regressor per tier, mixed by tier probability."""

    def __init__(self, n_tiers=3, classifier_estimators=200, regressor_estimators=300,
                 max_depth=8, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
                 min_child_weight=1, reg_lambda=1.0, random_state=SEED, n_jobs=-1):
        self.n_tiers = n_tiers
        self.classifier_estimators = classifier_estimators
        self.regressor_estimators = regressor_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        self.n_features_in_ = X.shape[1]

        # Terciles (or any quantile split) from the training ADR only.
        cuts = np.quantile(y, np.arange(1, self.n_tiers) / self.n_tiers)
        tiers = np.digitize(y, cuts)
        self.thresholds_ = cuts
        self.n_tiers_ = int(self.n_tiers)

        self.classifier_ = XGBClassifier(
            n_estimators=self.classifier_estimators, max_depth=self.max_depth,
            learning_rate=self.learning_rate, subsample=self.subsample,
            colsample_bytree=self.colsample_bytree, min_child_weight=self.min_child_weight,
            reg_lambda=self.reg_lambda, tree_method="hist", random_state=self.random_state,
            n_jobs=self.n_jobs, eval_metric="mlogloss",
        ).fit(X, tiers)

        self.regressors_ = []
        self.priors_ = []
        for tier in range(self.n_tiers_):
            in_tier = tiers == tier
            if in_tier.sum() < max(30, self.n_tiers):  # degenerate small tier: fall back to all rows
                self.regressors_.append(None)
                self.priors_.append(0.0)
                continue
            regressor = XGBRegressor(
                n_estimators=self.regressor_estimators, max_depth=self.max_depth,
                learning_rate=self.learning_rate, subsample=self.subsample,
                colsample_bytree=self.colsample_bytree, min_child_weight=self.min_child_weight,
                reg_lambda=self.reg_lambda, objective="reg:squarederror", tree_method="hist",
                random_state=self.random_state, n_jobs=self.n_jobs,
            ).fit(X[in_tier], y[in_tier])
            self.regressors_.append(regressor)
            self.priors_.append(float(in_tier.mean()))

        self.global_regressor_ = XGBRegressor(
            n_estimators=self.regressor_estimators, max_depth=self.max_depth,
            learning_rate=self.learning_rate, subsample=self.subsample,
            colsample_bytree=self.colsample_bytree, min_child_weight=self.min_child_weight,
            reg_lambda=self.reg_lambda, objective="reg:squarederror", tree_method="hist",
            random_state=self.random_state, n_jobs=self.n_jobs,
        ).fit(X, y)
        return self

    def _tier_probabilities(self, X):
        raw = self.classifier_.predict_proba(X)
        probabilities = np.zeros((len(X), self.n_tiers_))
        for column, label in enumerate(self.classifier_.classes_):
            probabilities[:, int(label)] = raw[:, column]
        return probabilities

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        probabilities = self._tier_probabilities(X)
        predictions = np.column_stack([
            self.global_regressor_.predict(X) if regressor is None else regressor.predict(X)
            for regressor in self.regressors_
        ])
        return (probabilities * predictions).sum(axis=1)

    @property
    def feature_importances_(self):
        total = sum(self.priors_) or 1.0
        importances = np.zeros(self.n_features_in_)
        for weight, regressor in zip(self.priors_, self.regressors_):
            if regressor is not None:
                importances += (weight / total) * regressor.feature_importances_
        return importances


MODEL = TwoStageXGBRegressor()

# Only a few meaningful switches: the tier count and the tree depth/rate that the errors showed matter.
GRID = {
    "n_tiers": [3],
    "max_depth": [6, 8],
    "learning_rate": [0.05, 0.1],
    "regressor_estimators": [300],
    "classifier_estimators": [200],
}
