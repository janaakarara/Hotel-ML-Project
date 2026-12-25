from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
CLASSIFICATION_ROOT = ROOT / "classification"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(CLASSIFICATION_ROOT) not in sys.path:
    sys.path.insert(0, str(CLASSIFICATION_ROOT))

from config import TARGET_CLASSIFICATION
from pipeline.preprocess import preprocess


def predict_uploaded_data(
    raw: pd.DataFrame, model: Pipeline, threshold: float
) -> pd.DataFrame:
    """Preprocess a sample and return its predictions."""
    if not 0 <= threshold <= 1:
        raise ValueError("The decision threshold must be between 0 and 1.")

    processed, _ = preprocess(raw)
    if processed.empty:
        raise ValueError("No rows remain after preprocessing.")

    expected_features = list(model.feature_names_in_)
    features = processed.drop(columns=[TARGET_CLASSIFICATION], errors="ignore")
    missing = sorted(set(expected_features) - set(features.columns))
    if missing:
        raise ValueError(
            "The uploaded CSV is missing model features: "
            f"{', '.join(missing)}"
        )

    features = features.loc[:, expected_features]
    if hasattr(model, "named_steps"):
        classes = list(model.named_steps["classifier"].classes_)
    else:  # e.g. VotingClassifier (ensemble): no pipeline steps
        classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("The selected model does not support class 1.")

    positive_probability = model.predict_proba(features)[:, classes.index(1)]
    predicted_class = (positive_probability >= threshold).astype(int)
    retained_rows = ~raw["DistributionChannel"].eq("Undefined").fillna(False)
    source_rows = np.flatnonzero(retained_rows.to_numpy()) + 1

    predictions = pd.DataFrame(
        {
            "Input row": source_rows,
            "Prediction": np.where(
                predicted_class == 1, "Canceled", "Not canceled"
            ),
            "Cancellation probability": positive_probability,
        }
    )

    return predictions
