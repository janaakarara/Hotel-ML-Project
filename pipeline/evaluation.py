"""Shared cross-validation and test-set metric helpers for the models."""

from __future__ import annotations

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_validate

from pipeline.data import SCORING


def cv_metrics(model, X, y, cv, n_jobs=1) -> dict:
    scores = cross_validate(
        model, X, y, cv=cv, scoring=SCORING, n_jobs=n_jobs,
        return_train_score=False,
    )
    summary = {}
    for metric_name in SCORING:
        fold_scores = scores[f"test_{metric_name}"]
        summary[f"cv_{metric_name}_mean"] = float(fold_scores.mean())
        summary[f"cv_{metric_name}_std"] = float(fold_scores.std())
    return summary


def test_metrics(model, X, y, threshold=None):
    """Test metrics for a fitted model.

    With ``threshold=None`` the model's own ``predict`` is used (KNN/LogReg
    tuned wrappers apply their tuned threshold internally); otherwise the
    given threshold is applied to the predicted probabilities.
    """
    probability = model.predict_proba(X)[:, 1]
    if threshold is None:
        prediction = model.predict(X)
    else:
        prediction = (probability >= threshold).astype(int)
    metrics = {
        "test_accuracy": accuracy_score(y, prediction),
        "test_precision": precision_score(y, prediction, zero_division=0),
        "test_recall": recall_score(y, prediction, zero_division=0),
        "test_f1": f1_score(y, prediction, zero_division=0),
        "test_roc_auc": roc_auc_score(y, probability),
        "test_pr_auc": average_precision_score(y, probability),
    }
    return {k: float(v) for k, v in metrics.items()}, prediction, probability
