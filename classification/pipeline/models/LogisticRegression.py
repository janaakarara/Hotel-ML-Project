from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, TunedThresholdClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    PolynomialFeatures,
    QuantileTransformer,
    RobustScaler,
    SplineTransformer,
    StandardScaler,
    TargetEncoder,
)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ARTIFACTS_DIR, RANDOM_STATE
from pipeline.artifacts import (
    dump_model,
    logreg_preprocessing_summary,
    run_grid_search,
    save_best_params,
    save_feature_importance,
    save_grid_results,
    save_plots,
    save_results,
    short_params,
)
from pipeline.data import SCORING, get_cv, load_data, split_data
from pipeline.evaluation import cv_metrics, test_metrics
from pipeline.transformers import LogTransformer

MODEL_NAME = "LogisticRegression"
LOG_COLUMNS = ["LeadTime", "ADR", "PreviousCancellations", "PreviousBookingsNotCanceled", "DaysInWaitingList"]
HIGH_CARD_COLUMNS = ["Country", "Agent", "Company"]  # target encoded
MAX_ITER = 1000
INTERACTION_NUMERIC = ["LeadTime", "ADR", "TotalOfSpecialRequests"]
INTERACTION_CATEGORICAL = ["MarketSegment", "DepositType", "CustomerType"]
EXPANDED_INTERACTION_NUMERIC = INTERACTION_NUMERIC + ["PreviousCancellations", "DaysInWaitingList"]
EXPANDED_INTERACTION_CATEGORICAL = INTERACTION_CATEGORICAL + ["AssignedRoomType", "Meal"]
SAVE_OUTPUTS = True  # save or not


def _impute_scale(imputer, scaler=None) -> Pipeline:
    steps = [("impute", imputer)]
    if scaler is not None:
        steps.append(("scale", scaler))
    return Pipeline(steps)


def build_interactions(
    X: pd.DataFrame,
    numeric_columns: list[str] | None = None,
    categorical_columns: list[str] | None = None,
) -> Pipeline:
    """Pairwise products of the selected columns (numeric ones scaled first)."""
    numeric = [c for c in (numeric_columns or INTERACTION_NUMERIC) if c in X.columns]
    categorical = [c for c in (categorical_columns or INTERACTION_CATEGORICAL) if c in X.columns]
    base = ColumnTransformer([
        ("numeric", _impute_scale(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categorical",
         Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                   ("onehot", OneHotEncoder(handle_unknown="ignore"))]),
         categorical),
    ])
    return Pipeline([
        ("base", base),
        # degree=(2, 2): pairs only, since single columns are already in the model
        ("pairs", PolynomialFeatures(degree=(2, 2), interaction_only=True, include_bias=False)),
        ("scale", StandardScaler(with_mean=False)),
    ])


_INTERACTION_COLUMNS = list(dict.fromkeys(
    [*EXPANDED_INTERACTION_NUMERIC, *EXPANDED_INTERACTION_CATEGORICAL]
))
STANDARD_INTERACTIONS = build_interactions(pd.DataFrame(columns=_INTERACTION_COLUMNS))
EXPANDED_INTERACTIONS = build_interactions(
    pd.DataFrame(columns=_INTERACTION_COLUMNS),
    numeric_columns=EXPANDED_INTERACTION_NUMERIC,
    categorical_columns=EXPANDED_INTERACTION_CATEGORICAL,
)
QUANTILE_SCALER = QuantileTransformer(
    output_distribution="normal", n_quantiles=1000,
    subsample=10000, random_state=RANDOM_STATE,
)

PARAM_GRID = {
    "classifier__C": [0.01, 0.1, 1, 10],
    "classifier__class_weight": [None, "balanced", {0: 1.0, 1: 2.0}],
    "preprocessor__log_numeric__log__apply": [True],
    "preprocessor__interactions": ["drop", STANDARD_INTERACTIONS, EXPANDED_INTERACTIONS],
    "preprocessor__log_numeric__spline": [
        SplineTransformer(n_knots=5, degree=3, knots="quantile"),
        SplineTransformer(n_knots=10, degree=3, knots="quantile"),
    ],
    "preprocessor__target__encode__smooth": ["auto", 10.0],
    "preprocessor__numeric__scale": [StandardScaler(), RobustScaler(), QUANTILE_SCALER],
}  # 4 x 3 x 3 x 2 x 2 x 3 = 432 candidates

# Classifier parameters actually tuned by the grid search above
SEARCHED_PARAMS = tuple(
    key.removeprefix("classifier__") for key in PARAM_GRID if key.startswith("classifier__")
)


def _summarize_value(key, value):
    if key.endswith("__spline"):
        return None if value == "passthrough" else value.n_knots
    if key.endswith("__numeric__scale"):
        if isinstance(value, QuantileTransformer):
            return f"QuantileTransformer({value.output_distribution})"
        return type(value).__name__
    if key.endswith("__interactions"):
        if str(value) == "drop":
            return "off"
        return "expanded" if "PreviousCancellations" in str(value) else "standard"
    return value


def summarize_search_space(param_grid) -> dict:
    """JSON-serializable union of searched values per parameter, in first-seen order."""
    blocks = param_grid if isinstance(param_grid, list) else [param_grid]
    summary, seen = {}, {}
    for block in blocks:
        for key, values in block.items():
            segment = key.split("__")[-1]
            name = "log_transform" if segment == "apply" else segment
            seen.setdefault(name, set())
            for value in values:
                summarized = _summarize_value(key, value)
                marker = json.dumps(summarized, sort_keys=True, default=str)
                if marker not in seen[name]:
                    seen[name].add(marker)
                    summary.setdefault(name, []).append(summarized)
    return summary


def build_pipeline(
    X: pd.DataFrame, config: str = "baseline", class_weight: str | dict[int, float] | None = None
) -> Pipeline:
    """Preprocessing + logistic regression."""
    tuned = config == "tuned"
    log_cols = [c for c in LOG_COLUMNS if c in X.columns]
    numeric_cols = [c for c in X.select_dtypes(include="number").columns if c not in log_cols]
    text_cols = X.select_dtypes(exclude="number").columns.tolist()
    high_card = [c for c in HIGH_CARD_COLUMNS if c in text_cols]
    categorical_cols = [c for c in text_cols if c not in high_card]

    preprocessor = ColumnTransformer(transformers=[
        ("numeric", _impute_scale(SimpleImputer(strategy="median"), StandardScaler()), numeric_cols),
        ("log_numeric",
         Pipeline([("impute", SimpleImputer(strategy="median")),
                   ("log", LogTransformer(apply=tuned)),
                   ("spline", SplineTransformer(n_knots=5, degree=3, knots="quantile") if tuned else "passthrough"),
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
        ("interactions", build_interactions(X) if tuned else "drop", list(X.columns)),
    ])
    # L2 regularization is the scikit-learn default.
    classifier = LogisticRegression(
        C=1.0, solver="lbfgs", class_weight=class_weight, max_iter=MAX_ITER
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def params_of(model, threshold=None) -> dict:
    params = short_params(
        model, names=SEARCHED_PARAMS, extra=logreg_preprocessing_summary(model)
    )
    if threshold is not None:
        params["threshold"] = threshold
    return params


def main() -> None:
    out = ROOT / ARTIFACTS_DIR / "classification" / "logistic_regression"

    X, y = load_data()
    print(f"Rows: {len(X):,} | features: {X.shape[1]} | cancel rate: {y.mean():.2%}")
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
    cv = get_cv()

    # Baseline: default settings, threshold 0.50
    print("\n[1/2] Baseline logistic regression ...")
    baseline = build_pipeline(X_train)
    base_cv = cv_metrics(baseline, X_train, y_train, cv)
    start = time.perf_counter()
    baseline.fit(X_train, y_train)
    base_fit_time = time.perf_counter() - start
    base_test, base_pred, base_proba = test_metrics(baseline, X_test, y_test)

    # Tuned: grid search, then threshold tuning on the winner
    print("[2/2] Tuned logistic regression: grid search ...")
    start = time.perf_counter()
    grid = run_grid_search(
        build_pipeline(X_train, "tuned"), PARAM_GRID, X_train, y_train,
        cv=cv, scoring=SCORING, refit="pr_auc",
        n_jobs=4, verbose=2,  # run the fits in parallel on the CPU cores
    )
    grid_time = time.perf_counter() - start
    best = params_of(grid.best_estimator_)
    print(f"  Best: C={best['C']}, class_weight={best['class_weight']}, "
          f"log={best['log_transform']}, spline_knots={best['spline_knots']}, "
          f"interactions={best['interactions']}, "
          f"target_smooth={best['target_smooth']}, "
          f"numeric_scaler={best['numeric_scaler']} "
          f"| CV PR-AUC = {grid.best_score_:.4f}")

    print("  Tuning decision threshold (best F1) ...")
    tuned = TunedThresholdClassifierCV(
        grid.best_estimator_, scoring="f1", cv=cv,
    )
    start = time.perf_counter()
    tuned.fit(X_train, y_train)  # threshold is chosen on training data only
    threshold_time = time.perf_counter() - start
    search_time = grid_time + threshold_time
    threshold = float(tuned.best_threshold_)
    print(f"  Chosen threshold: {threshold:.4f}")
    tuned_cv = cv_metrics(tuned, X_train, y_train, cv)
    tuned_test, tuned_pred, tuned_proba = test_metrics(tuned, X_test, y_test)
    best_params = params_of(tuned.estimator_, threshold=threshold)

    rows = [
        {
            "task": "classification", "model": MODEL_NAME, "config": "baseline",
            "params": json.dumps(params_of(baseline)),
            "fit_time_s": base_fit_time, "search_time_s": 0.0,
            **base_cv, **base_test,
        },
        {
            "task": "classification", "model": MODEL_NAME, "config": "tuned",
            "params": json.dumps(best_params),
            "fit_time_s": threshold_time, "search_time_s": search_time,
            **tuned_cv, **tuned_test,
        },
    ]

    if SAVE_OUTPUTS:
        out.mkdir(parents=True, exist_ok=True)
        save_results(rows, out / "logreg_classification_results.csv", merge_key="config")
        save_best_params(out / "logreg_best_params.json", {
            "best_params": best_params,
            "search_space": summarize_search_space(PARAM_GRID),
            "cv_folds": cv.n_splits,
            "random_state": RANDOM_STATE,
        })
        save_grid_results(
            grid, out / "logreg_grid_search_results.csv",
            rank_metric="pr_auc", extra_columns=("mean_fit_time", "mean_score_time"),
            param_labelers={
                "param_preprocessor__interactions": lambda v: (
                    "off" if str(v) == "drop"
                    else "expanded" if "PreviousCancellations" in str(v)
                    else "standard"
                )
            },
        )
        save_plots(out, y_test, {
            "baseline": {"pred": base_pred, "proba": base_proba, "threshold": 0.5},
            "tuned": {"pred": tuned_pred, "proba": tuned_proba, "threshold": threshold},
        }, prefix="logreg", display_name="LogReg", operating_points="per_result")
        for fi_config, fitted_model in (("baseline", baseline), ("tuned", tuned)):
            save_feature_importance(
                out, fitted_model,
                filename_prefix=f"logreg_{fi_config}",
                title=f"LogReg {fi_config} permutation importance (top 20)",
                xlabel="Mean drop in PR-AUC", kind="permutation",
                X_test=X_test, y_test=y_test,
            )
        dump_model(baseline, out / "logreg_classifier_baseline.joblib", compress=3)
        dump_model(tuned, out / "logreg_classifier_tuned.joblib", compress=3)
    else:
        print("\nSkipping file saving (SAVE_OUTPUTS=False).")

    print("\n=== Logistic regression results ===")
    print(f"  {'metric':<10} {'base CV':>8} {'tuned CV':>9} {'base test':>10} {'tuned test':>11}")
    for name in SCORING:
        print(f"  {name:<10} {base_cv[f'cv_{name}_mean']:>8.4f} "
              f"{tuned_cv[f'cv_{name}_mean']:>9.4f} "
              f"{base_test[f'test_{name}']:>10.4f} "
              f"{tuned_test[f'test_{name}']:>11.4f}")
    if SAVE_OUTPUTS:
        print(f"\nSaved to: {out.resolve()}")


if __name__ == "__main__":
    main()
