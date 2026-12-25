from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ARTIFACTS_DIR, RANDOM_STATE, TARGET_CLASSIFICATION, TEST_SIZE, RF_HGB_THRESHOLD
from pipeline.artifacts import dump_model, run_grid_search, save_best_params, save_feature_importance, save_plots, save_results, short_params
from pipeline.data import SCORING, get_cv, load_data, split_data
from pipeline.evaluation import cv_metrics, nested_cv_metrics, test_metrics
from pipeline.thresholds import choose_threshold, fbeta_scorer

MODEL_NAME = "RandomForest"
OUTPUT_DIR = ROOT / ARTIFACTS_DIR / "classification" / "random_forest"
# Speed tradeoff (was 500): 200 trees is past the usual accuracy plateau
# for this dataset size, and cuts every fit's cost by ~2.5x.
N_ESTIMATORS = 200
# Speed tradeoff: sample 16 of the 72 grid combinations instead of the
# exhaustive search (seeded, reproducible). Raise for a wider search.
RANDOMIZED_N_ITER = 16

# For now hyperparameters are selected by F0.5 (F-beta with beta=0.5,
# precision weighted twice recall) at the default 0.5 cut-off. Deployed
# thresholds are chosen from OOF predictions in main (baseline:
# precision_target, tuned: equal).
GRID_REFIT_METRIC = "f05"
# Local scoring dict only: do NOT add f05 to the shared SCORING in
# pipeline/data.py, because the other model scripts import it.
RF_SCORING = {**SCORING, "f05": fbeta_scorer(beta=0.5)}

# Optional nested-CV estimate of the tuned procedure (outer folds x full grid
# search -- expensive, hence off by default). When enabled it uses a smaller
# 3-fold inner CV (see main) to keep runtime manageable; the default 5-fold
# outer CV is kept.
RUN_NESTED_CV = False
NESTED_INNER_SPLITS = 3
PARAM_GRID = {
    "classifier__min_samples_leaf": [1, 2, 4],
    "classifier__max_depth": [None, 20],
    "classifier__max_features": ["sqrt", "log2"],
    "classifier__min_samples_split": [2, 5],
    "classifier__class_weight": [
        {0: 1.0, 1: 1.5},
        {0: 1.0, 1: 2.5},
        {0: 1.0, 1: 4.0},
    ],
    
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
            (
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                numeric_features,
            ),
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                categorical_features,
            ),
        ]
    )
    classifier_params = {
        "n_estimators": N_ESTIMATORS,
        "random_state": RANDOM_STATE,
    }
    if config == "baseline":
        # n_jobs=-1 (was 1) and no per-tree verbose output: identical trees
        # given the same random_state, just far fewer wasted seconds.
        classifier_params.update(
            n_jobs=-1,
            class_weight="balanced",
        )
    elif config == "tuned":
        # Searched parameters come from the grid search (see main);
        # bootstrap/OOB are always on for the tuned forest.
        classifier_params.update(n_jobs=-1, bootstrap=True, oob_score=True)
    else:
        raise ValueError(f"Unknown Random Forest config: {config!r}")

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(**classifier_params)),
    ])





def oob_metrics(model: Pipeline, y_train, threshold: float = 0.5) -> dict:
    """Out-of-bag metrics for a fitted forest """
    clf = model.named_steps["classifier"]
    proba = clf.oob_decision_function_[:, 1]

    # A row that was never out-of-bag gets NaN; drop those rows.
    mask = ~np.isnan(proba)
    y_true = np.asarray(y_train)[mask]
    proba = proba[mask]
    pred = (proba >= threshold).astype(int)

    metrics = {
        "oob_accuracy": accuracy_score(y_true, pred),
        "oob_precision": precision_score(y_true, pred, zero_division=0),
        "oob_recall": recall_score(y_true, pred, zero_division=0),
        "oob_f1": f1_score(y_true, pred, zero_division=0),
        "oob_roc_auc": roc_auc_score(y_true, proba),
        "oob_pr_auc": average_precision_score(y_true, proba),
        "oob_score_sklearn": clf.oob_score_,
    }
    return {name: float(value) for name, value in metrics.items()}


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

    grid_size = 1
    for values in PARAM_GRID.values():
        grid_size *= len(values)
    print("\nRandom Forest randomized search ...")
    print(f"  Grid size: {grid_size} combinations "
          f"(sampling {RANDOMIZED_N_ITER} with seed {RANDOM_STATE})")
    print(f"  Refit metric: {GRID_REFIT_METRIC} "
          f"(F0.5: F-beta beta=0.5 at threshold 0.5, for now)")
    # Parallelize across candidates/folds instead of inside each forest:
    # the search template uses single-threaded trees (n_jobs=1) while the
    # search itself runs with n_jobs=-1. Same trees given the same seed.
    search_template = build_pipeline(X_train, "tuned")
    search_template.set_params(classifier__n_jobs=1)
    # verbose=2: print one line per candidate/fold fit so progress (and any
    # failing fit) is visible instead of minutes of silence.
    print("  Running search (verbose=2: one line per fold fit) ...", flush=True)
    search_started = time.perf_counter()
    search = run_grid_search(
        search_template, PARAM_GRID, X_train, y_train,
        cv=cv, scoring=RF_SCORING, refit=GRID_REFIT_METRIC,
        n_jobs=-1, verbose=2,
        path=OUTPUT_DIR / "random_forest_grid_search_results.csv",
        rank_metric=GRID_REFIT_METRIC, print_best=True,
        extra_columns=("mean_fit_time", "mean_score_time"),
        randomized_n_iter=RANDOMIZED_N_ITER, random_state=RANDOM_STATE,
    )
    print(f"  Chosen refit metric: {GRID_REFIT_METRIC} | "
          f"best score = {search.best_score_:.4f} | "
          f"best params = {search.best_params_}")
    tuned_search_time = time.perf_counter() - search_started

    for config in ("baseline", "tuned"):
        print(f"\n[{1 if config == 'baseline' else 2}/2] Random Forest {config} ...")
        model = build_pipeline(X_train, config)
        if config == "tuned":
            model.set_params(**search.best_params_)
        # NOTE: for the tuned model these cv_* scores are optimistic
        # (selection-biased): the same folds were used to pick the
        # hyperparameters and the threshold. The unbiased numbers are
        # nested_* (only when RUN_NESTED_CV is enabled) and test_*.
        print(f"  Computing {cv.n_splits}-fold CV metrics for {config} ...", flush=True)
        cv_summary = cv_metrics(model, X_train, y_train, cv)
        print(f"  CV metrics done for {config} "
              f"(accuracy = {cv_summary['cv_accuracy_mean']:.4f}).", flush=True)

        threshold_started = time.perf_counter()
        # Sequential folds: both forests already use n_jobs=-1 internally,
        # so parallel folds on top would only oversubscribe the cores.
        print(f"  Computing OOF predictions for {config} "
              f"({cv.n_splits} folds, verbose=1) ...", flush=True)
        oof_probability = cross_val_predict(
            model,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=1,
            verbose=1,
        )[:, 1]
        print(f"  OOF predictions done for {config}.", flush=True)
        if config == "baseline":
            baseline_threshold, _, _ = choose_threshold(
                y_train, oof_probability,
                mode="precision_target", target_precision=RF_HGB_THRESHOLD,
            )
        else:
            threshold_mode = "equal"
            tuned_threshold, oof_precision, oof_recall = choose_threshold(
                y_train, oof_probability,
                mode=threshold_mode, target_precision=RF_HGB_THRESHOLD,
            )
            tuned_search_time += time.perf_counter() - threshold_started
            print(
                f"  OOF threshold ({threshold_mode}) = {tuned_threshold:.4f} | "
                f"precision = {oof_precision:.4f} | recall = {oof_recall:.4f}"
            )

        print(f"  Fitting final {config} model on full train set ...", flush=True)
        fit_started = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time = time.perf_counter() - fit_started
        threshold = baseline_threshold if config == "baseline" else tuned_threshold

        # OOB metrics: tuned config only (oob_score=True in the tuned pipeline)
        oob = oob_metrics(model, y_train, threshold) if config == "tuned" else {}

        metrics, prediction, probability = test_metrics(
            model, X_test, y_test, threshold
        )

        # Optional (off by default: outer folds x full grid search). Inner CV
        # is reduced to NESTED_INNER_SPLITS (3) folds here to keep runtime
        # manageable; outer CV stays the usual 5 folds of `cv`. Training
        # data only -- the test set is never used for tuning/thresholding.
        nested_summary = {}
        if config == "tuned" and RUN_NESTED_CV:
            print("\n  Running nested CV for the tuned config (expensive) ...")
            nested_started = time.perf_counter()
            inner_cv = StratifiedKFold(
                n_splits=NESTED_INNER_SPLITS, shuffle=True,
                random_state=RANDOM_STATE,
            )
            nested_summary = nested_cv_metrics(
                lambda X_sub: build_pipeline(X_sub, "tuned"),
                PARAM_GRID, X_train, y_train, cv, inner_cv,
                scoring=RF_SCORING, refit=GRID_REFIT_METRIC,
                target_precision=RF_HGB_THRESHOLD,
                threshold_mode=threshold_mode,
            )
            tuned_search_time += time.perf_counter() - nested_started
            print(f"  Nested CV F1 = {nested_summary['nested_f1_mean']:.4f} "
                  f"+/- {nested_summary['nested_f1_std']:.4f}")

        params = json.dumps(short_params(model, names=SEARCHED_PARAMS), sort_keys=True, default=str)
        result_rows.append({
            "task": "classification",
            "model": MODEL_NAME,
            "config": config,
            "params": params,
            "selection_metric": (
                ""
                if config == "baseline"
                else f"grid search refit={GRID_REFIT_METRIC} (F0.5 at threshold 0.5, for now); {threshold_mode} threshold on OOF predictions"
            ),
            "fit_time_s": fit_time,
            "search_time_s": tuned_search_time if config == "tuned" else 0.0,
            **cv_summary,
            **nested_summary,
            **oob,
            **metrics,
        })
        fitted_models[config] = model
        test_results[config] = {
            "pred": prediction,
            "proba": probability,
        }
        oob_text = f"OOB Accuracy = {oob['oob_accuracy']:.4f} | " if oob else ""
        print(
            f"  CV Accuracy = {cv_summary['cv_accuracy_mean']:.4f} | "
            f"{oob_text}"
            f"test Accuracy = {metrics['test_accuracy']:.4f}"
        )

    print("\nSaving results, best params, plots, feature importance "
          "and models ...", flush=True)
    save_results(
        result_rows,
        OUTPUT_DIR / "random_forest_classification_results.csv",
        merge_key="model", merge_values=MODEL_NAME,
    )
    save_best_params(OUTPUT_DIR / "random_forest_best_params.json", {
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
        "cv_metrics_note": "tuned cv_* are selection-biased; use test_* or nested_*",
    })
    save_plots(OUTPUT_DIR, y_test, test_results,
               prefix="random_forest", display_name="Random Forest",
               threshold=tuned_threshold, operating_points="tuned",
               threshold_label=threshold_mode, title_suffix="")
    for fi_config in ("baseline", "tuned"):
        save_feature_importance(
            OUTPUT_DIR, fitted_models[fi_config],
            filename_prefix=f"random_forest_{fi_config}",
            title=f"Random Forest {fi_config} feature importance (top 20)",
            xlabel="Mean decrease in impurity", kind="impurity",
        )

    baseline_path = OUTPUT_DIR / "random_forest_classifier_baseline.joblib"
    tuned_path = OUTPUT_DIR / "random_forest_classifier_tuned.joblib"
    dump_model(fitted_models["baseline"], baseline_path, compress=3)
    dump_model(fitted_models["tuned"], tuned_path, compress=3)

    display_columns = [
        "config",
        "cv_accuracy_mean",
        "cv_f1_mean",
        "oob_accuracy",
        "oob_f1",
        "oob_roc_auc",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_roc_auc",
        "test_pr_auc",
        "fit_time_s",
    ]
    print("\n=== Random Forest results ===")
    print(pd.DataFrame(result_rows)[display_columns].round(4).to_string(index=False))
    print(f"\nSaved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
