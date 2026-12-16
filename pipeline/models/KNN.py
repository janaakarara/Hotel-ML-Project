from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import TunedThresholdClassifierCV  
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    ParameterGrid,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ARTIFACTS_DIR, KNN_LOGREG_THRESHOLD, RANDOM_STATE
from pipeline.artifacts import dump_model, knn_preprocessing_summary, run_grid_search, save_best_params, save_grid_results, save_plots, save_results, short_params
from pipeline.data import N_SPLITS, SCORING, get_cv, load_data, split_data
from pipeline.evaluation import cv_metrics, test_metrics
from pipeline.torch import TorchKNNClassifier
from pipeline.thresholds import precision_floor_scorer
from pipeline.transformers import LogTransformer

MODEL_NAME = "KNN"
LOG_COLUMNS = ["LeadTime", "ADR"]  # log transform is a tuned option

FULL_GRID = {
    "classifier__n_neighbors": [21, 31, 41, 61],
    "classifier__weights": ["distance"],
    "classifier__p": [1],
    "preprocessor__log_numeric__log__apply": [True],
    "preprocessor__transformer_weights": [
        {"target": 1.0, "categorical": 0.5},
        {"target": 2.0, "categorical": 0.5},
        {"target": 3.0, "categorical": 0.5},
    ],
}


LDA_GRID = {
    "classifier__n_neighbors": [21, 41, 61, 101, 151],
    "classifier__weights": ["uniform", "distance"],
    "classifier__p": [1],
    "preprocessor__log_numeric__log__apply": [True, False],
}
# Classifier parameters actually tuned by the grid searches above
SEARCHED_PARAMS = tuple(
    key.removeprefix("classifier__") for key in FULL_GRID if key.startswith("classifier__")
)

# Pipeline
def build_pipeline(X: pd.DataFrame, use_lda: bool = False) -> Pipeline:
    """Full model: preprocessing + (optional LDA) + KNN. Reusable by the inference code."""
    log_cols = [c for c in LOG_COLUMNS if c in X.columns]
    numeric_cols = [
        c for c in X.select_dtypes(include="number").columns if c not in log_cols
    ]

    # Country, Agent, Company are target encoded; other text columns are one-hot
    categorical_cols = X.select_dtypes(exclude="number").columns.tolist()
    high_card = [c for c in ["Country", "Agent", "Company"] if c in categorical_cols]
    categorical_cols = [c for c in categorical_cols if c not in high_card]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "log_numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("log", LogTransformer(apply=False)),
                        ("scale", StandardScaler()),
                    ]
                ),
                log_cols,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            ),
            (
                "target",
                Pipeline([
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    ("encode", TargetEncoder(
                        target_type="binary",
                        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
                    )),
                    ("scale", StandardScaler()),
                ]),
                high_card,
            ),
        ],
        sparse_threshold=0,  # dense output: faster distance computation for KNN
    )
    steps = [("preprocessor", preprocessor)]
    if use_lda:
        # Two classes, so LDA reduces all features to one column.
        steps.append(("lda", LinearDiscriminantAnalysis()))
    steps.append(("classifier", TorchKNNClassifier()))
    return Pipeline(steps)


# Evaluation
def tune(X_train, y_train, cv, param_grid: dict, use_lda: bool = False):
    """Grid search on accuracy, then pick the threshold (training data only)."""
    t0 = time.perf_counter()
    grid = run_grid_search(
        build_pipeline(X_train, use_lda=use_lda), param_grid, X_train, y_train,
        cv=cv, scoring=SCORING, refit="pr_auc",
        n_jobs=1, verbose=2,  # GPU is shared; parallel workers would fight over it
    )
    search_time = time.perf_counter() - t0

    # Highest recall with precision >= floor
    print(f"  Tuning decision threshold (precision floor {KNN_LOGREG_THRESHOLD}) ...")
    t0 = time.perf_counter()
    model = TunedThresholdClassifierCV(
        grid.best_estimator_,
        scoring=precision_floor_scorer(),
        cv=cv,
        n_jobs=1,
    )
    model.fit(X_train, y_train)
    search_time += time.perf_counter() - t0
    return grid, model, search_time, float(model.best_threshold_)


def main() -> None:
    gpu = (
        "GPU - " + torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else "CPU (CUDA not available!)"
    )
    print(f"Compute device: {gpu}")
    out = ROOT / ARTIFACTS_DIR / "classification" / "knn"
    out.mkdir(parents=True, exist_ok=True)

    X, y = load_data()
    print(f"Rows: {len(X):,} | features: {X.shape[1]} | cancel rate: {y.mean():.2%}")

    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
    cv = get_cv()

    # ---------------- Baseline (sklearn defaults: k=5, uniform, Euclidean) ------
    print("\n[1/3] Baseline KNN ...")
    baseline = build_pipeline(X_train)
    base_cv = cv_metrics(baseline, X_train, y_train, cv)
    t0 = time.perf_counter()
    baseline.fit(X_train, y_train)
    base_fit_time = time.perf_counter() - t0
    base_test, base_pred, base_proba = test_metrics(baseline, X_test, y_test)
    print(f"  CV Accuracy = {base_cv['cv_accuracy_mean']:.4f} | test Accuracy = {base_test['test_accuracy']:.4f}")
    # ---------------- Tuned (original features) ----------------
    print("\n[2/3] Tuned KNN ...")
    grid, tuned, search_time, threshold = tune(X_train, y_train, cv, FULL_GRID)
    tuned_cv = cv_metrics(tuned, X_train, y_train, cv)
    tuned_test, tuned_pred, tuned_proba = test_metrics(tuned, X_test, y_test)
    best_params = {**short_params(grid.best_estimator_, names=SEARCHED_PARAMS, extra=knn_preprocessing_summary(grid.best_estimator_)), "threshold": threshold}
    print(f"  Best params: {best_params}")
    print(f"  CV Accuracy = {tuned_cv['cv_accuracy_mean']:.4f} | test Accuracy = {tuned_test['test_accuracy']:.4f}")

    # ---------------- Tuned + LDA ----------------
    print("\n[3/3] Tuned KNN with LDA ...")
    lda_grid, lda, lda_search_time, lda_threshold = tune(
        X_train, y_train, cv, LDA_GRID, use_lda=True
    )
    lda_cv = cv_metrics(lda, X_train, y_train, cv)
    lda_test, lda_pred, lda_proba = test_metrics(lda, X_test, y_test)
    lda_params = {**short_params(lda_grid.best_estimator_, names=SEARCHED_PARAMS, extra=knn_preprocessing_summary(lda_grid.best_estimator_)), "threshold": lda_threshold}
    print(f"  Best params: {lda_params}")
    print(f"  CV Accuracy = {lda_cv['cv_accuracy_mean']:.4f} | test Accuracy = {lda_test['test_accuracy']:.4f}")

    # Save 
    rows = [
        {
            "task": "classification", "model": MODEL_NAME, "config": "baseline",
            "params": json.dumps(short_params(baseline, names=SEARCHED_PARAMS, extra=knn_preprocessing_summary(baseline))), "selection_metric": "",
            "fit_time_s": base_fit_time, "search_time_s": 0.0,
            **base_cv, **base_test,
        },
        {
            "task": "classification", "model": MODEL_NAME, "config": "tuned",
            "params": json.dumps(best_params),
            "selection_metric": f"accuracy (grid search), recall at precision >= {KNN_LOGREG_THRESHOLD} (threshold)",
            "fit_time_s": float(grid.refit_time_), "search_time_s": search_time,
            **tuned_cv, **tuned_test,
        },
        {
            "task": "classification", "model": MODEL_NAME, "config": "tuned_lda",
            "params": json.dumps(lda_params),
            "selection_metric": f"accuracy (grid search), recall at precision >= {KNN_LOGREG_THRESHOLD} (threshold)",
            "fit_time_s": float(lda_grid.refit_time_), "search_time_s": lda_search_time,
            **lda_cv, **lda_test,
        },
    ]
    save_results(rows, out / "knn_classification_results.csv",
                 merge_key="model", merge_values=MODEL_NAME)

    save_grid_results(grid, out / "knn_grid_search_results.csv",
                      rank_metric="accuracy",
                      extra_columns=("mean_fit_time", "mean_score_time"))
    save_best_params(out / "knn_best_params.json", {
        "best_params": best_params,
        "search_space": {k: list(v) for k, v in FULL_GRID.items()},
        "scoring": "accuracy", "cv_folds": N_SPLITS, "random_state": RANDOM_STATE})
    save_grid_results(lda_grid, out / "knn_lda_grid_search_results.csv",
                      rank_metric="accuracy",
                      extra_columns=("mean_fit_time", "mean_score_time"))
    save_best_params(out / "knn_lda_best_params.json", {
        "best_params": lda_params,
        "search_space": {k: list(v) for k, v in LDA_GRID.items()},
        "scoring": "accuracy", "cv_folds": N_SPLITS, "random_state": RANDOM_STATE})
    save_plots(
        out, y_test,
        {"baseline": {"pred": base_pred, "proba": base_proba},
         "tuned": {"pred": tuned_pred, "proba": tuned_proba},
         "tuned_lda": {"pred": lda_pred, "proba": lda_proba}},
        prefix="knn", display_name="KNN", threshold=threshold,
        operating_points="tuned", threshold_label="precision-floor",
        strict_half=True,
    )
    
    dump_model(tuned, out / "knn_classifier_tuned.joblib", compress=3)
    dump_model(lda, out / "knn_classifier_tuned_lda.joblib", compress=3)
    dump_model(baseline, out / "knn_classifier_baseline.joblib", compress=3) 

    print("\n=== KNN results ===")
    print(pd.DataFrame(rows)[["config", "cv_accuracy_mean", "cv_f1_mean", "test_accuracy",
                              "test_precision", "test_recall", "test_f1", "test_roc_auc",
                              "test_pr_auc", "fit_time_s"]].round(4).to_string(index=False))
    print(f"\nSaved to: {out.resolve()}")

if __name__ == "__main__":
    from pipeline.models.KNN import main as _main

    _main()