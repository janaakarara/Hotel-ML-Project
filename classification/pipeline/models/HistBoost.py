from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ARTIFACTS_DIR, RANDOM_STATE, TARGET_CLASSIFICATION, TEST_SIZE, RF_HGB_THRESHOLD
from pipeline.artifacts import dump_model, run_grid_search, save_best_params, save_feature_importance, save_plots, save_results, short_params
from pipeline.data import SCORING, get_cv, load_data, split_data
from pipeline.evaluation import cv_metrics_from_oof, nested_cv_metrics, test_metrics
from pipeline.thresholds import choose_threshold, fbeta_scorer

MODEL_NAME = "HistGradientBoosting"
FILE_PREFIX = "hist_gradient_boosting"
OUTPUT_DIR = ROOT / ARTIFACTS_DIR / "classification" / "hist_gradient_boosting"

# For now hyperparameters are selected by F0.5 (F-beta with beta=0.5,
# precision weighted twice recall) at the default 0.5 cut-off. The deployed
# tuned threshold still uses precision_target mode at MAIN_TARGET.
MAIN_TARGET = RF_HGB_THRESHOLD

# Local scoring dict only: do NOT add the f05 scorer to the shared SCORING
# in pipeline/data.py, because the other model scripts import it.
SEARCH_SCORING = {**SCORING, "f05": fbeta_scorer(beta=0.5)}
GRID_REFIT_METRIC = "f05"

# Above this many combinations the full grid is replaced by a randomized
# search sampling RANDOMIZED_N_ITER candidates (see main).
MAX_GRID_COMBINATIONS = 200
RANDOMIZED_N_ITER = 40

# Optional nested-CV estimate of the tuned procedure (outer folds x full grid
# search -- expensive, hence off by default). When enabled it uses a smaller
# 3-fold inner CV (see main) to keep runtime manageable; the default 5-fold
# outer CV is kept.
RUN_NESTED_CV = False
NESTED_INNER_SPLITS = 3

# NOTE: max_iter is no longer searched -- it is fixed at 500 in both configs
# (see build_pipeline) and early stopping decides the actual iteration count
# (reported as n_iter_). max_bins stays at 255 only: sklearn requires
# max_bins <= 255, and every previous max_bins=511 candidate failed (all 324
# such rows in the old grid-search CSV have NaN scores).
PARAM_GRID = {
    "classifier__learning_rate": [0.03, 0.05, 0.1],
    "classifier__max_leaf_nodes": [15,24,31],
    "classifier__min_samples_leaf": [20,40,50],
    "classifier__class_weight": [
        {0: 1.0, 1: 1.5},
        {0: 1.0, 1: 2.5},
        {0: 1.0, 1: 4.0},
    ],
    "classifier__l2_regularization": [0.0, 1.0, 5.0],
    "classifier__max_bins": [255],

}
# Classifier parameters actually tuned by the search above: real
# classifier__ keys only (thresholds are not model hyperparameters and must
# never appear in PARAM_GRID).
SEARCHED_PARAMS = tuple(
    key.removeprefix("classifier__")
    for key in PARAM_GRID
    if key.startswith("classifier__")
)


def grid_combination_count(param_grid: dict) -> int:
    """Number of candidate combinations in a dict-of-lists param grid."""
    total = 1
    for values in param_grid.values():
        total *= len(values)
    return int(total)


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
        # Fixed high cap for BOTH configs (not searched): early stopping
        # (n_iter_no_change) decides the actual number of iterations.
        "max_iter": 500,
        "early_stopping": True,
        "validation_fraction": 0.1,
        "n_iter_no_change": 30,
        "random_state": RANDOM_STATE,
    }
    if config == "baseline":
        classifier_params.update(class_weight="balanced")
    elif config == "tuned":
        # No tuned-only fixed params: every other classifier parameter
        # (learning_rate, l2_regularization, max_bins, ...) comes from the
        # grid search in main (see PARAM_GRID). The previous tuned-only
        # max_iter/l2_regularization override was dead code -- max_iter is
        # now fixed above for both configs and l2_regularization is searched.
        pass
    else:
        raise ValueError(f"Unknown config: {config!r}")

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", HistGradientBoostingClassifier(**classifier_params)),
    ])


def print_categorical_cardinalities(X: pd.DataFrame) -> list[tuple[str, int]]:
    """Print the category count of each categorical feature in ``X``.

    Warns when any feature exceeds the largest searched ``max_bins``:
    HistGradientBoosting requires at most ``max_bins`` unique categories
    per categorical feature, so such a feature would make candidates fail.
    Returns the list of (feature, n_categories) exceeding the limit.
    """
    categorical_features = X.select_dtypes(exclude="number").columns.tolist()
    max_bins_limit = max(PARAM_GRID["classifier__max_bins"])
    print("\nCategorical feature cardinalities:")
    exceeding = []
    for feature in categorical_features:
        n_categories = int(X[feature].nunique(dropna=False))
        print(f"  {feature}: {n_categories} categories")
        if n_categories > max_bins_limit:
            exceeding.append((feature, n_categories))
    if exceeding:
        details = ", ".join(f"{name} ({n})" for name, n in exceeding)
        print(
            f"  WARNING: categorical feature(s) exceed max_bins="
            f"{max_bins_limit}: {details}. HistGradientBoosting requires "
            f"at most max_bins unique categories per categorical feature."
        )
    return exceeding


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    cv = get_cv()
    print(f"Rows: {len(X):,} | features: {X.shape[1]} | cancel rate: {y.mean():.2%}")
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
    print_categorical_cardinalities(X_train)

    result_rows = []
    test_results = {}
    fitted_models = {}
    tuned_threshold = 0.5
    baseline_threshold = 0.5
    threshold_mode = "equal"

    grid_size = grid_combination_count(PARAM_GRID)
    randomized_n_iter = (
        RANDOMIZED_N_ITER if grid_size > MAX_GRID_COMBINATIONS else None
    )
    search_kind = (
        f"RandomizedSearchCV (n_iter={randomized_n_iter}, sampled from the "
        f"full grid)" if randomized_n_iter is not None else "GridSearchCV (full grid)"
    )
    print(f"\n{MODEL_NAME} search ...")
    print(f"  Search type: {search_kind}")
    print(f"  Grid size: {grid_size} combinations "
          f"(full-grid limit {MAX_GRID_COMBINATIONS})")
    print(f"  Refit metric: {GRID_REFIT_METRIC} "
          f"(F0.5: F-beta beta=0.5 at threshold 0.5, for now)")
    search_started = time.perf_counter()
    # verbose=2: print one line per candidate/fold fit so progress (and any
    # failing fit) is visible instead of minutes of silence.
    print("  Running search (verbose=2: one line per fold fit) ...", flush=True)
    search = run_grid_search(
        build_pipeline(X_train, "tuned"), PARAM_GRID, X_train, y_train,
        cv=cv, scoring=SEARCH_SCORING, refit=GRID_REFIT_METRIC,
        n_jobs=-1, verbose=2,
        path=OUTPUT_DIR / f"{FILE_PREFIX}_grid_search_results.csv",
        rank_metric=GRID_REFIT_METRIC, print_best=True,
        extra_columns=("mean_fit_time", "mean_score_time"),
        randomized_n_iter=randomized_n_iter, random_state=RANDOM_STATE,
    )
    # Fail loudly on NaN scores instead of silently ranking failed
    # candidates last (e.g. the old max_bins=511 rows were all NaN).
    cv_results = pd.DataFrame(search.cv_results_)
    mean_score_columns = [
        column for column in cv_results.columns if column.startswith("mean_test_")
    ]
    nan_row_count = int(cv_results[mean_score_columns].isna().any(axis=1).sum())
    print(f"  Grid search rows with NaN scores: {nan_row_count} / {len(cv_results)}")
    if nan_row_count:
        raise RuntimeError(
            f"{nan_row_count} of {len(cv_results)} grid-search candidates have "
            f"NaN scores in cv_results_ (failed fits); refusing to select "
            f"hyperparameters from a partially failed search. See "
            f"{FILE_PREFIX}_grid_search_results.csv."
        )
    print(f"  Chosen refit metric: {GRID_REFIT_METRIC} | "
          f"best score = {search.best_score_:.4f} | "
          f"best params = {search.best_params_}")

    tuned_search_time = time.perf_counter() - search_started

    for config in ("baseline", "tuned"):
        print(f"\n[{1 if config == 'baseline' else 2}/2] {MODEL_NAME} {config} ...")
        model = build_pipeline(X_train, config)
        if config == "tuned":
            model.set_params(**search.best_params_)

        threshold_started = time.perf_counter()
        print(f"  Computing OOF predictions for {config} "
              f"({cv.n_splits} folds, verbose=1) ...", flush=True)
        oof_probability = cross_val_predict(
            model,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=-1,
            verbose=1,
        )[:, 1]
        print(f"  OOF predictions done for {config}.", flush=True)
        if config == "baseline":
            baseline_threshold, _, _ = choose_threshold(
                y_train, oof_probability,
                mode="equal", target_precision=MAIN_TARGET,
            )
        else:
            threshold_mode = "precision_target"
            tuned_threshold, oof_precision, oof_recall = choose_threshold(
                y_train, oof_probability,
                mode=threshold_mode, target_precision=MAIN_TARGET,
            )
            print(
                f"  OOF threshold ({threshold_mode} @ "
                f"precision >= {MAIN_TARGET:.2f}) = {tuned_threshold:.4f} | "
                f"precision = {oof_precision:.4f} | recall = {oof_recall:.4f}"
            )
            tuned_search_time += time.perf_counter() - threshold_started
        threshold = baseline_threshold if config == "baseline" else tuned_threshold

        # CV metrics at this config's chosen threshold (same decision rule
        # as the test metrics below), computed from the OOF probabilities
        # above -- no extra cross-validation pass.
        # NOTE: for the tuned model these cv_* scores are optimistic
        # (selection-biased): the same folds were used to pick the
        # hyperparameters and the threshold. The unbiased numbers are
        # nested_* (only when RUN_NESTED_CV is enabled) and test_*.
        cv_summary = cv_metrics_from_oof(
            y_train, oof_probability, cv, X_train, threshold
        )

        print(f"  Fitting final {config} model on full train set ...", flush=True)
        fit_started = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time = time.perf_counter() - fit_started
        # Actual iterations used by the final (full-train) classifier;
        # max_iter is only a 500 cap, early stopping decides this.
        n_iter = int(np.asarray(model.named_steps["classifier"].n_iter_).flat[0])
        print(f"  n_iter_ = {n_iter}")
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
                scoring=SEARCH_SCORING, refit=GRID_REFIT_METRIC,
                target_precision=MAIN_TARGET, n_jobs=-1,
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
                else f"grid search refit={GRID_REFIT_METRIC} (F0.5 at threshold 0.5, for now); {threshold_mode} threshold (precision >= {MAIN_TARGET:.2f}) on OOF predictions"
            ),
            "fit_time_s": fit_time,
            "search_time_s": tuned_search_time if config == "tuned" else 0.0,
            "n_iter_": n_iter,
            **cv_summary,
            **nested_summary,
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

    print("\nSaving results, best params, plots, feature importance "
          "and models ...", flush=True)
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
            MAIN_TARGET
            if threshold_mode == "precision_target"
            else None
        ),
        "cv_folds": cv.n_splits,
        "test_size": TEST_SIZE,
        "cv_metrics_note": "tuned cv_* are selection-biased; use test_* or nested_*",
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
        "n_iter_",
    ]
    print(f"\n=== {MODEL_NAME} results ===")
    print(pd.DataFrame(result_rows)[display_columns].round(4).to_string(index=False))
    print(f"\nSaved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()