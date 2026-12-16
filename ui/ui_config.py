import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ARTIFACTS_DIR

CLASSIFICATION_DIR = ROOT / ARTIFACTS_DIR / "classification"

# Sidebar name -> (folder, file prefix)
CLASSIFICATION_MODELS = {
    "KNN": ("knn", "knn"),
    "Logistic Regression": ("logistic_regression", "logreg"),
    "Random Forest": ("random_forest", "random_forest"),
    "Hist Gradient Boosting": ("hist_gradient_boosting", "hist_gradient_boosting"),
    "RF-HGB Ensemble": ("rf_hgb_ensemble", "rf_hgb_ensemble_1.0"),
}

# Sidebar name -> {config: saved joblib filename}; empty = no saved model yet
MODEL_FILES = {
    "KNN": {
        "baseline": "knn_classifier_baseline.joblib",
        "tuned": "knn_classifier_tuned.joblib",
        "tuned_lda": "knn_classifier_tuned_lda.joblib",
    },
    "Logistic Regression": {
        "baseline": "logreg_classifier_baseline.joblib",
        "tuned": "logreg_classifier_tuned.joblib",
    },
    "Random Forest": {
        "baseline": "random_forest_classifier_baseline.joblib",
        "tuned": "random_forest_classifier_tuned.joblib",
    },
    "Hist Gradient Boosting": {
        "baseline": "hist_gradient_boosting_classifier_baseline.joblib",
        "tuned": "hist_gradient_boosting_classifier_tuned.joblib",
    },
    "RF-HGB Ensemble": {
        "ensemble": "rf_hgb_ensemble_1.0.joblib",
    },
}

# Legacy fallback thresholds for plain-pipeline models whose saved
# artifacts predate threshold recording (wrappers carry their own)
MODEL_THRESHOLDS = {
    ("Random Forest", "tuned"): 0.5757,
    ("Hist Gradient Boosting", "tuned"): 0.6379,
    ("RF-HGB Ensemble", "ensemble"): 0.6020,
}

METRICS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-score",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
}

PARAM_NAMES = {"apply": "log_transform", "transformer_weights": "feature_weights"}
SCORE_LABELS = {"acc": "Accuracy", "pr_auc": "PR-AUC"}
