from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold,
    TunedThresholdClassifierCV,
)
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

from config import ARTIFACTS_DIR, KNN_LOGREG_THRESHOLD, RANDOM_STATE
from pipeline.artifacts import dump_model, logreg_preprocessing_summary, run_grid_search, save_best_params, save_grid_results, save_plots, save_results, short_params
from pipeline.data import SCORING, get_cv, load_data, split_data
from pipeline.evaluation import cv_metrics, test_metrics
from pipeline.thresholds import precision_floor_scorer
from pipeline.transformers import LogTransformer

MODEL_NAME = "LogisticRegression"
LOG_COLUMNS = [ # log transform is a tuned option
    "LeadTime",
    "ADR",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "DaysInWaitingList",
]
HIGH_CARD_COLUMNS = ["Country", "Agent", "Company"]  # target encoded
MAX_ITER = 1000
# Columns combined in pairs when interactions are on
INTERACTION_NUMERIC = ["LeadTime", "ADR", "TotalOfSpecialRequests"]
INTERACTION_CATEGORICAL = ["MarketSegment", "DepositType", "CustomerType"]
# Expanded interaction set, searched as its own grid variant
EXPANDED_INTERACTION_NUMERIC = INTERACTION_NUMERIC + [
    "PreviousCancellations",
    "DaysInWaitingList",
]
EXPANDED_INTERACTION_CATEGORICAL = INTERACTION_CATEGORICAL + [
    "AssignedRoomType",
    "Meal",
]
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
    numeric = [c for c in (numeric_columns or INTERACTION_NUMERIC) if c in X.columns]
    categorical = [
        c for c in (categorical_columns or INTERACTION_CATEGORICAL) if c in X.columns
    ]
    base = ColumnTransformer([
        (
            "numeric",
            _impute_scale(SimpleImputer(strategy="median"), StandardScaler()),
            numeric,
        ),
        (
            "categorical",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical,
        ),
    ])
    return Pipeline([
        ("base", base),
        # degree=(2, 2): pairs only, since single columns are already in the model
        ("pairs", PolynomialFeatures(
            degree=(2, 2), interaction_only=True, include_bias=False
        )),
        ("scale", StandardScaler(with_mean=False)),
    ])


# JSON-serializable summary of the search space below (for logreg_best_params.json).
SEARCH_SPACE = {
    "C": [0.01, 0.1, 1, 10],
    "class_weight": [None, "balanced", "{0: 1.0, 1: 2.0}"],
    "log_transform": [False, True],
    "spline_knots": [None, 5, 10],
    "target_smooth": ["auto", 10.0, 100.0],
    "numeric_scaler": ["StandardScaler", "RobustScaler", "QuantileTransformer(normal)"],
    "interactions": ["off", "standard", "expanded"],
}
# Classifier parameters actually tuned by the grid search in build_param_grid
SEARCHED_PARAMS = ("C", "class_weight")


def build_param_grid(X: pd.DataFrame) -> list[dict]:
    
    spline_5 = SplineTransformer(n_knots=5, degree=3, knots="quantile")
    spline_10 = SplineTransformer(n_knots=10, degree=3, knots="quantile")
    standard_interactions = build_interactions(X)
    expanded_interactions = build_interactions(
        X,
        numeric_columns=EXPANDED_INTERACTION_NUMERIC,
        categorical_columns=EXPANDED_INTERACTION_CATEGORICAL,
    )
    quantile_scaler = QuantileTransformer(
        output_distribution="normal",
        n_quantiles=1000,
        subsample=10000,
        random_state=RANDOM_STATE,
    )

    def block(**updates):
        # Defaults = the previously tuned configuration.
        params = {
            "classifier__C": [1],
            "classifier__class_weight": ["balanced"],
            "preprocessor__log_numeric__log__apply": [True],
            "preprocessor__log_numeric__spline": [spline_5],
            "preprocessor__target__encode__smooth": ["auto"],
            "preprocessor__numeric__scale": [StandardScaler()],
            "preprocessor__interactions": [standard_interactions],
        }
        params.update(updates)
        return params

    return [
        # 1) Core L2 grid: regularization, class weighting, log/spline, interactions.
        #    4 C values x 3 class weights x 2 log x 3 spline x 2 interactions = 144
        block(
            classifier__C=[0.01, 0.1, 1, 10],
            classifier__class_weight=[None, "balanced", {0: 1.0, 1: 2.0}],
            preprocessor__log_numeric__log__apply=[False, True],
            preprocessor__log_numeric__spline=["passthrough", spline_5, spline_10],
            preprocessor__interactions=["drop", standard_interactions],
        ),
        # 2) Preprocessing variants around the tuned configuration:
        #    target-encoder smoothing, numeric scaler, expanded interactions.
        #    3 C x 3 smooth x 3 scalers x 2 interactions = 54
        block(
            classifier__C=[0.1, 1, 10],
            preprocessor__target__encode__smooth=["auto", 10.0, 100.0],
            preprocessor__numeric__scale=[
                StandardScaler(),
                RobustScaler(),
                quantile_scaler,
            ],
            preprocessor__interactions=[standard_interactions, expanded_interactions],
        ),
    ]


# Pipeline
def build_pipeline(
    X: pd.DataFrame, class_weight: str | dict[int, float] | None = None
) -> Pipeline:
    log_cols = [c for c in LOG_COLUMNS if c in X.columns]
    numeric_cols = [
        c for c in X.select_dtypes(include="number").columns if c not in log_cols
    ]
    text_cols = X.select_dtypes(exclude="number").columns.tolist()
    high_card = [c for c in HIGH_CARD_COLUMNS if c in text_cols]
    categorical_cols = [c for c in text_cols if c not in high_card]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                _impute_scale(SimpleImputer(strategy="median"), StandardScaler()),
                numeric_cols,
            ),
            (
                "log_numeric",
                Pipeline([
                    ("impute", SimpleImputer(strategy="median")),
                    ("log", LogTransformer(apply=False)),
                    ("spline", "passthrough"),  # off in the baseline
                    ("scale", StandardScaler()),
                ]),
                log_cols,
            ),
            (
                "categorical",
                Pipeline([
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                categorical_cols,
            ),
            (
                "target",
                Pipeline([
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    ("encode", TargetEncoder(
                        target_type="binary",
                        cv=StratifiedKFold(
                            n_splits=5, shuffle=True, random_state=RANDOM_STATE
                        ),
                    )),
                    ("scale", StandardScaler()),
                ]),
                high_card,
            ),
            ("interactions", "drop", list(X.columns)),  # off in the baseline
        ]
    )
    # L2 regularization is the scikit-learn default.
    classifier = LogisticRegression(
        C=1.0, solver="lbfgs", class_weight=class_weight, max_iter=MAX_ITER
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


# Evaluation
def main() -> None:
    out = ROOT / ARTIFACTS_DIR / "classification" / "logistic_regression"

    X, y = load_data()
    print(f"Rows: {len(X):,} | features: {X.shape[1]} | cancel rate: {y.mean():.2%}")

    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
    cv = get_cv()

    # ---------------- Baseline (default settings, threshold 0.50) ----------------
    print("\n[1/2] Baseline logistic regression ...")
    baseline = build_pipeline(X_train)
    base_cv = cv_metrics(baseline, X_train, y_train, cv)
    t0 = time.perf_counter()
    baseline.fit(X_train, y_train)
    base_fit_time = time.perf_counter() - t0
    base_test, base_pred, base_proba = test_metrics(baseline, X_test, y_test)

    # ------- Tuned (grid search + tuned threshold) -------------------------------
    print("[2/2] Tuned logistic regression: grid search ...")
    t0 = time.perf_counter()
    grid = run_grid_search(
        build_pipeline(X_train), build_param_grid(X_train), X_train, y_train,
        cv=cv, scoring=SCORING, refit="pr_auc",
        n_jobs=4, verbose=2,  # run the fits in parallel on the CPU cores
    )
    grid_time = time.perf_counter() - t0
    best = short_params(grid.best_estimator_, names=SEARCHED_PARAMS, extra=logreg_preprocessing_summary(grid.best_estimator_))
    print(f"  Best: C={best['C']}, class_weight={best['class_weight']}, "
          f"log={best['log_transform']}, spline_knots={best['spline_knots']}, "
          f"interactions={best['interactions']}, "
          f"target_smooth={best['target_smooth']}, "
          f"numeric_scaler={best['numeric_scaler']} "
          f"| CV PR-AUC = {grid.best_score_:.4f}")

    print(f"  Tuning decision threshold (precision floor {KNN_LOGREG_THRESHOLD}) ...")
    tuned = TunedThresholdClassifierCV(
        grid.best_estimator_,
        scoring=precision_floor_scorer(),
        cv=cv,
    )
    t0 = time.perf_counter()
    tuned.fit(X_train, y_train)  # threshold is chosen on training data only
    threshold_time = time.perf_counter() - t0
    search_time = grid_time + threshold_time
    threshold = float(tuned.best_threshold_)
    if tuned.best_score_ == 0:
        print(f"  WARNING: no threshold reached precision {KNN_LOGREG_THRESHOLD}")
    print(f"  Chosen threshold: {threshold:.4f}")
    tuned_cv = cv_metrics(tuned, X_train, y_train, cv)
    tuned_test, tuned_pred, tuned_proba = test_metrics(tuned, X_test, y_test)
    best_params = {**short_params(tuned.estimator_, names=SEARCHED_PARAMS, extra=logreg_preprocessing_summary(tuned.estimator_)), "threshold": threshold}

    # ---------------- Save -------------------------------------------------------
    rows = [
        {
            "task": "classification", "model": MODEL_NAME, "config": "baseline",
            "params": json.dumps(short_params(baseline, names=SEARCHED_PARAMS, extra=logreg_preprocessing_summary(baseline))),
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
        save_results(rows, out / "logreg_classification_results.csv",
                     merge_key="config")
        save_best_params(out / "logreg_best_params.json", {
            "best_params": best_params,
            "search_space": SEARCH_SPACE,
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
    # Run through the package path so the saved models can be loaded elsewhere.
    from pipeline.models.LogisticRegression import main as _main

    _main() 