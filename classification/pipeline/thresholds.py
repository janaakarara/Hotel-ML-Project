import numpy as np
from sklearn.metrics import (
    fbeta_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from config import RF_HGB_THRESHOLD


def _equal_mode_score(y_true, y_pred) -> float:
    """Negative |precision - recall| (maximized: closest to equal)."""
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    return -abs(precision - recall)


def equal_mode_scorer():
    return make_scorer(_equal_mode_score)


def fbeta_scorer(beta=0.5):
    return make_scorer(fbeta_score, beta=beta, zero_division=0)


def choose_threshold(y_true, probability, mode="equal", target_precision=RF_HGB_THRESHOLD):
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    precision, recall = precision[:-1], recall[:-1]

    if mode == "equal":
        index = int(np.argmin(np.abs(precision - recall)))
    elif mode == "precision_target":
        eligible = np.flatnonzero(precision >= target_precision)
        index = int(eligible[0]) if len(eligible) else int(np.argmax(precision))
    else:
        raise ValueError(f"Unknown THRESHOLD_MODE: {mode!r}")

    return (
        float(thresholds[index]),
        float(precision[index]),
        float(recall[index]),
    )
