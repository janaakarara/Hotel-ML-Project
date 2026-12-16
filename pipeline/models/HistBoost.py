from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ARTIFACTS_DIR, RANDOM_STATE, TARGET_CLASSIFICATION, TEST_SIZE, RF_HGB_THRESHOLD
from pipeline.artifacts import dump_model, run_grid_search, save_best_params, save_feature_importance, save_plots, save_results, short_params
from pipeline.data import SCORING, get_cv, load_data, split_data
from pipeline.evaluation import cv_metrics, test_metrics
from pipeline.thresholds import choose_threshold

MODEL_NAME = "HistGradientBoosting"
FILE_PREFIX = "hist_gradient_boosting"
OUTPUT_DIR = ROOT / ARTIFACTS_DIR / "classification" / "hist_gradient_boosting"

GRID_REFIT_METRIC = "f1"  # must be a key in SCORING
PARAM_GRID = {
    "classifier__learning_rate": [0.03, 0.05, 0.1],
    "classifier__max_leaf_nodes": [15, 31],
    "classifier__min_samples_leaf": [20, 50],
    "classifier__class_weight": [
        {0: 1.0, 1: 1.5},
        {0: 1.0, 1: 2.5},
        {0: 1.0, 1: 4.0},
    ],
    "classifier__max_iter": [100, 200, 300],
    "classifier__l2_regularization": [0.0, 1.0, 5.0],
    "classifier__max_bins": [255, 511],

}
# Classifier parameters actually tuned by the grid search above
SEARCHED_PARAMS = tuple(key.removeprefix("classifier__") for key in PARAM_GRID)


def build_pipeline(
    X: pd.DataFrame, config: str = "baseline"
) -> Pipeline:
    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = X.select_dtypes(exclude="number").columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", numeric_features),
            (
                "categorical",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                ),
                categorical_features,
            ),
        ]
    )
    # ColumnTransformer outputs numeric columns first, then categorical.
    categorical_mask = (
        [False] * len(numeric_features) + [True] * len(categorical_features)
    )

    classifier_params = {
        "categorical_features": categorical_mask,
        "early_stopping": True,
        "validation_fraction": 0.1,
        "n_iter_no_change": 30,
        "random_state": RANDOM_STATE,
    }
    if config == "baseline":
        classifier_params.update(class_weight="balanced")
    elif config == "tuned":
        # Searched parameters come from the grid search (see main);
        # these non-searched settings stay fixed for the tuned model.
        classifier_params.update(max_iter=500, l2_regularization=1.0)
    else:
        raise ValueError(f"Unknown config: {config!r}")

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", HistGradientBoostingClassifier(**classifier_params)),
    ])





def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    cv = get_cv()
    print(f"Rows: {len(X):,} | features: {X.shape[1]} | cancel rate: {y.mean():.2%}")
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")

    result_rows = []
    test_results = {}
    fitted_models = {}
    tuned_threshold = 0.5
    baseline_threshold = 0.5
    threshold_mode = "equal"

    print(f"\n{MODEL_NAME} grid search ...")
    search_started = time.perf_counter()
    search = run_grid_search(
        build_pipeline(X_train, "tuned"), PARAM_GRID, X_train, y_train,
        cv=cv, scoring=SCORING, refit=GRID_REFIT_METRIC,
        n_jobs=-1, verbose=1,
        path=OUTPUT_DIR / f"{FILE_PREFIX}_grid_search_results.csv",
        rank_metric=GRID_REFIT_METRIC, print_best=True,
        extra_columns=("mean_fit_time", "mean_score_time"),
    )
    tuned_search_time = time.perf_counter() - search_started

    for config in ("baseline", "tuned"):
        print(f"\n[{1 if config == 'baseline' else 2}/2] {MODEL_NAME} {config} ...")
        model = build_pipeline(X_train, config)
        if config == "tuned":
            model.set_params(**search.best_params_)
        cv_summary = cv_metrics(model, X_train, y_train, cv)

        threshold_started = time.perf_counter()
        oof_probability = cross_val_predict(
            model,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        if config == "baseline":
            baseline_threshold, _, _ = choose_threshold(
                y_train, oof_probability,
                mode="equal", target_precision=RF_HGB_THRESHOLD,
            )
        else:
            threshold_mode = "precision_target"
            tuned_threshold, oof_precision, oof_recall = choose_threshold(
                y_train, oof_probability,
                mode=threshold_mode, target_precision=RF_HGB_THRESHOLD,
            )
            tuned_search_time += time.perf_counter() - threshold_started
            print(
                f"  OOF threshold ({threshold_mode}) = {tuned_threshold:.4f} | "
                f"precision = {oof_precision:.4f} | recall = {oof_recall:.4f}"
            )
        fit_started = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time = time.perf_counter() - fit_started
        threshold = baseline_threshold if config == "baseline" else tuned_threshold
        metrics, prediction, probability = test_metrics(
            model, X_test, y_test, threshold
        )
        params = json.dumps(short_params(model, names=SEARCHED_PARAMS), sort_keys=True, default=str)
        result_rows.append({
            "task": "classification",
            "model": MODEL_NAME,
            "config": config,
            "params": params,
            "selection_metric": (
                ""
                if config == "baseline"
                else f"grid search ({GRID_REFIT_METRIC}); {threshold_mode} threshold on OOF predictions"
            ),
            "fit_time_s": fit_time,
            "search_time_s": tuned_search_time if config == "tuned" else 0.0,
            **cv_summary,
            **metrics,
        })
        fitted_models[config] = model
        test_results[config] = {
            "pred": prediction,
            "proba": probability,
        }
        print(
            f"  CV Accuracy = {cv_summary['cv_accuracy_mean']:.4f} | "
            f"test Accuracy = {metrics['test_accuracy']:.4f}"
        )

    save_results(
        result_rows,
        OUTPUT_DIR / f"{FILE_PREFIX}_classification_results.csv",
        merge_key="model", merge_values=MODEL_NAME,
    )
    save_best_params(OUTPUT_DIR / f"{FILE_PREFIX}_best_params.json", {
        "best_params": json.loads(result_rows[1]["params"]),
        "decision_threshold": tuned_threshold,
        "baseline_threshold": baseline_threshold,
        "threshold_mode": threshold_mode,
        "target_precision": (
            RF_HGB_THRESHOLD
            if threshold_mode == "precision_target"
            else None
        ),
        "cv_folds": cv.n_splits,
        "test_size": TEST_SIZE,
    })
    save_plots(OUTPUT_DIR, y_test, test_results,
               prefix=FILE_PREFIX, display_name=MODEL_NAME,
               threshold=tuned_threshold, operating_points="tuned",
               threshold_label=threshold_mode, title_suffix="")
    for fi_config in ("baseline", "tuned"):
        save_feature_importance(
            OUTPUT_DIR, fitted_models[fi_config],
            filename_prefix=f"{FILE_PREFIX}_{fi_config}",
            title=f"{MODEL_NAME} {fi_config} permutation importance (top 20)",
            xlabel="Mean drop in PR-AUC", kind="permutation",
            X_test=X_test, y_test=y_test,
        )

    baseline_path = OUTPUT_DIR / f"{FILE_PREFIX}_classifier_baseline.joblib"
    tuned_path = OUTPUT_DIR / f"{FILE_PREFIX}_classifier_tuned.joblib"
    dump_model(fitted_models["baseline"], baseline_path, compress=3)
    dump_model(fitted_models["tuned"], tuned_path, compress=3)

    display_columns = [
        "config",
        "cv_accuracy_mean",
        "cv_f1_mean",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_roc_auc",
        "test_pr_auc",
        "fit_time_s",
    ]
    print(f"\n=== {MODEL_NAME} results ===")
    print(pd.DataFrame(result_rows)[display_columns].round(4).to_string(index=False))
    print(f"\nSaved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()