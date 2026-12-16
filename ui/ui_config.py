from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CLASSIFICATION_ROOT = ROOT / "classification"
CLASSIFICATION_DIR = CLASSIFICATION_ROOT / "artifacts" / "classification"

REGRESSION_DIR = ROOT / "regression"
REGRESSION_OUT = REGRESSION_DIR / "outputs"
REGRESSION_ARTIFACTS = REGRESSION_DIR / "artifacts"

CLUSTERING_DIR = ROOT / "clustering"
CLUSTERING_MODELS_DIR = CLUSTERING_DIR / "clustering"
CLUSTERING_ARTIFACTS = CLUSTERING_DIR / "artifacts" / "joblib"

# Sidebar name -> (folder, file prefix)
CLASSIFICATION_MODELS = {
    "KNN": ("knn", "knn"),
    "Logistic Regression": ("logistic_regression", "logreg"),
    "Random Forest": ("random_forest", "random_forest"),
    "Hist Gradient Boosting": ("hist_gradient_boosting", "hist_gradient_boosting"),
    "RF-HGB Ensemble": ("rf_hgb_ensemble", "ensemble"),
}

# Sidebar name -> prefix used for files in regression/outputs and regression/artifacts
REGRESSION_MODELS = {
    "Linear Regression": "linear_regression",
    "Random Forest": "random_forest",
    "XGBoost": "xgboost",
    "XGBoost (Optuna)": "xgboost_tuned",
    "XGBoost Two-Stage": "xgboost_two_stage",
    "XGBoost Stacking": "xgboost_stacking",
    "Neural Network": "neural_network",
    "Neural Network (Embeddings)": "neural_network_embeddings",
}

# Sidebar name -> folder under clustering/clustering/
CLUSTERING_MODELS = {
    "KMeans": "kmeans",
    "Gaussian Mixture (GMM)": "gmm",
    "Agglomerative": "agglomerative",
    "DBSCAN": "dbscan",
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
        "baseline": "ensemble_classifier_baseline.joblib",
        "tuned": "ensemble_classifier_tuned.joblib",
    },
}

# Decision thresholds for plain-pipeline models (tuned wrappers carry their own)
MODEL_THRESHOLDS = {
    ("Random Forest", "tuned"): 0.5757,
    ("Hist Gradient Boosting", "tuned"): 0.6379,
    ("RF-HGB Ensemble", "baseline"): 0.5946,
    ("RF-HGB Ensemble", "tuned"): 0.5561,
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
