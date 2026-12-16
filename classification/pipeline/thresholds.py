import numpy as np
from sklearn.metrics import (
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from config import KNN_LOGREG_THRESHOLD, RF_HGB_THRESHOLD


def recall_at_precision_floor(y_true, y_pred) -> float:
    if precision_score(y_true, y_pred, zero_division=0) < KNN_LOGREG_THRESHOLD:
        return 0.0
    return recall_score(y_true, y_pred, zero_division=0)


def precision_floor_scorer():
    return make_scorer(recall_at_precision_floor)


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
