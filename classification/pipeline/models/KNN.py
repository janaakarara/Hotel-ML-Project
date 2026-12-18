from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, TunedThresholdClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ARTIFACTS_DIR, RANDOM_STATE
from pipeline.artifacts import (
    dump_model,
    knn_preprocessing_summary,
    run_grid_search,
    save_best_params,
    save_grid_results,
    save_feature_importance,
    save_plots,
    save_results,
    short_params,
)
from pipeline.data import N_SPLITS, SCORING, get_cv, load_data, split_data
from pipeline.evaluation import cv_metrics, test_metrics
from pipeline.torch import TorchKNNClassifier
from pipeline.thresholds import equal_mode_scorer
from pipeline.transformers import LogTransformer

MODEL_NAME = "KNN"
LOG_COLUMNS = ["LeadTime", "ADR", "PreviousCancellations", "PreviousBookingsNotCanceled"]  # skewed; log is a tuned option
HIGH_CARD_COLUMNS = ["Country", "Agent", "Company"]  # target encoded
OUT = ROOT / ARTIFACTS_DIR / "classification" / "knn"
SAVE_FEATURE_IMPORTANCE = False  # compute permutation importance on save

FULL_GRID = {
    "classifier__n_neighbors": [21, 31, 41, 61, 81, 101, 151],
    "classifier__weights": ["distance"],
    "classifier__p": [1],
    "preprocessor__log_numeric__log__apply": [True],
    "preprocessor__transformer_weights": [
        {"target": 1.0, "categorical": 0.5},
        {"target": 2.0, "categorical": 0.5},
        {"target": 3.0, "categorical": 0.5},
        {"target": 4.0, "categorical": 0.5},
        {"target": 5.0, "categorical": 0.5},
        {"target": 3.0, "categorical": 0.25},
    ],
}  # 7 k values x 6 weight options = 42 candidates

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


def build_pipeline(X: pd.DataFrame, use_lda: bool = False) -> Pipeline:
    """Preprocessing + (optional LDA) + KNN."""
    log_cols = [c for c in LOG_COLUMNS if c in X.columns]
    numeric_cols = [c for c in X.select_dtypes(include="number").columns if c not in log_cols]
    text_cols = X.select_dtypes(exclude="number").columns.tolist()
    high_card = [c for c in HIGH_CARD_COLUMNS if c in text_cols]
    categorical_cols = [c for c in text_cols if c not in high_card]

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric",
             Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
             numeric_cols),
            ("log_numeric",
             Pipeline([("impute", SimpleImputer(strategy="median")),
                       ("log", LogTransformer(apply=False)),
                       ("scale", StandardScaler())]),
             log_cols),
            ("categorical",
             Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                       ("onehot", OneHotEncoder(handle_unknown="ignore"))]),
             categorical_cols),
            ("target",
             Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                       ("encode", TargetEncoder(
                           target_type="binary",
                           cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE))),
                       ("scale", StandardScaler())]),
             high_card),
        ],
        sparse_threshold=0,  # dense output: faster distance computation for KNN
    )

    steps = [("preprocessor", preprocessor)]
    if use_lda:  # two classes, so LDA reduces all features to one column
        steps.append(("lda", LinearDiscriminantAnalysis()))
    steps.append(("classifier", TorchKNNClassifier()))
    return Pipeline(steps)


def params_of(model, threshold=None) -> dict:
    params = short_params(
        model, names=SEARCHED_PARAMS, extra=knn_preprocessing_summary(model)
    )
    if threshold is not None:
        params["threshold"] = threshold
    return params


def tune(X_train, y_train, cv, param_grid: dict, use_lda: bool = False):
    """Grid search, then pick the decision threshold (training data only)."""
    start = time.perf_counter()
    grid = run_grid_search(
        build_pipeline(X_train, use_lda=use_lda), param_grid, X_train, y_train,
        cv=cv, scoring=SCORING, refit="pr_auc",
        n_jobs=4, verbose=1,  # GPU is shared; parallel workers would fight over it
    )
    search_time = time.perf_counter() - start

    print("  Tuning decision threshold (equal mode: precision = recall) ...")
    start = time.perf_counter()
    model = TunedThresholdClassifierCV(
        grid.best_estimator_, scoring=equal_mode_scorer(), cv=cv, n_jobs=4,
    )
    model.fit(X_train, y_train)
    search_time += time.perf_counter() - start
    return grid, model, search_time, float(model.best_threshold_)


def main() -> None:
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (CUDA not available!)"
    print(f"Compute device: {'GPU - ' + device if torch.cuda.is_available() else device}")
    
    OUT.mkdir(parents=True, exist_ok=True)

    X, y = load_data()
    print(f"Rows: {len(X):,} | features: {X.shape[1]} | cancel rate: {y.mean():.2%}")
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
    cv = get_cv()

    # Baseline: sklearn-style defaults (k=5, uniform weights, Euclidean)
    print("\n[1/3] Baseline KNN ...")
    baseline = build_pipeline(X_train)
    base_cv = cv_metrics(baseline, X_train, y_train, cv)
    start = time.perf_counter()
    baseline.fit(X_train, y_train)
    base_fit_time = time.perf_counter() - start
    base_test, base_pred, base_proba = test_metrics(baseline, X_test, y_test)
    print(f"  CV Accuracy = {base_cv['cv_accuracy_mean']:.4f} | test Accuracy = {base_test['test_accuracy']:.4f}")

    rows = [{
        "task": "classification", "model": MODEL_NAME, "config": "baseline",
        "params": json.dumps(params_of(baseline)), "selection_metric": "",
        "fit_time_s": base_fit_time, "search_time_s": 0.0,
        **base_cv, **base_test,
    }]
    plot_results = {"baseline": {"pred": base_pred, "proba": base_proba}}
    fitted = {"baseline": baseline}
    searches = {}  # label -> (grid, params dict, filename prefix)

    variants = [
        ("tuned", FULL_GRID, False, "knn"),
        ("tuned_lda", LDA_GRID, True, "knn_lda"),
    ]
    for label, grid_def, use_lda, prefix in variants:
        step = 2 if label == "tuned" else 3
        print(f"\n[{step}/3] {'Tuned KNN with LDA' if use_lda else 'Tuned KNN'} ...")
        grid, model, search_time, threshold = tune(
            X_train, y_train, cv, grid_def, use_lda=use_lda
        )
        cv_summary = cv_metrics(model, X_train, y_train, cv)
        test, pred, proba = test_metrics(model, X_test, y_test)
        params = params_of(grid.best_estimator_, threshold=threshold)
        print(f"  Best params: {params}")
        print(f"  CV Accuracy = {cv_summary['cv_accuracy_mean']:.4f} | test Accuracy = {test['test_accuracy']:.4f}")

        rows.append({
            "task": "classification", "model": MODEL_NAME, "config": label,
            "params": json.dumps(params),
            "selection_metric": "pr_auc (grid search), equal threshold (precision = recall)",
            "fit_time_s": float(grid.refit_time_), "search_time_s": search_time,
            **cv_summary, **test,
        })
        plot_results[label] = {"pred": pred, "proba": proba}
        fitted[label] = model
        searches[label] = (grid, params, grid_def, prefix)

    # Save artifacts
    save_results(rows, OUT / "knn_classification_results.csv",
                 merge_key="model", merge_values=MODEL_NAME)
    for grid, params, grid_def, prefix in searches.values():
        save_grid_results(grid, OUT / f"{prefix}_grid_search_results.csv",
                          rank_metric="pr_auc",
                          extra_columns=("mean_fit_time", "mean_score_time"))
        save_best_params(OUT / f"{prefix}_best_params.json", {
            "best_params": params,
            "search_space": {k: list(v) for k, v in grid_def.items()},
            "scoring": "pr_auc", "cv_folds": N_SPLITS, "random_state": RANDOM_STATE})
    save_plots(OUT, y_test, plot_results,
               prefix="knn", display_name="KNN",
               threshold=searches["tuned"][1]["threshold"],
               operating_points="tuned", threshold_label="precision-floor",
               strict_half=True)
    dump_model(fitted["tuned"], OUT / "knn_classifier_tuned.joblib", compress=3)
    dump_model(fitted["tuned_lda"], OUT / "knn_classifier_tuned_lda.joblib", compress=3)
    dump_model(fitted["baseline"], OUT / "knn_classifier_baseline.joblib", compress=3)
    if SAVE_FEATURE_IMPORTANCE:
        for fi_config in ("baseline", "tuned", "tuned_lda"):
            save_feature_importance(
                OUT, fitted[fi_config],
                filename_prefix=f"knn_{fi_config}",
                title=f"KNN {fi_config} permutation importance (top 20)",
                xlabel="Mean drop in PR-AUC", kind="permutation",
                X_test=X_test, y_test=y_test, n_jobs=4,
            )

    print("\n=== KNN results ===")
    print(pd.DataFrame(rows)[["config", "cv_accuracy_mean", "cv_f1_mean", "test_accuracy",
                              "test_precision", "test_recall", "test_f1", "test_roc_auc",
                              "test_pr_auc", "fit_time_s"]].round(4).to_string(index=False))
    print(f"\nSaved to: {OUT.resolve()}")


if __name__ == "__main__":
    main()
