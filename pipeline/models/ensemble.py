from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ARTIFACTS_DIR, RANDOM_STATE, TARGET_CLASSIFICATION, TEST_SIZE, RF_HGB_THRESHOLD
from pipeline.artifacts import dump_model, save_feature_importance, save_plots, save_results, save_table
from pipeline.data import SCORING, get_cv, load_data, split_data
from pipeline.evaluation import cv_metrics, test_metrics
from pipeline.thresholds import choose_threshold

OUTPUT_DIR = ROOT / ARTIFACTS_DIR / "classification" / "rf_hgb_ensemble_1.0"
MODELS = ("random_forest", "hist_gradient_boosting", "ensemble")
THRESHOLD_MODE = "equal"

# "voting" averages the two probabilities (cheap, hard to overfit).
# "stacking" trains a logistic-regression meta-model on out-of-fold
# predictions (higher ceiling, roughly 5x slower).
ENSEMBLE_KIND = "voting"
ENSEMBLE_WEIGHTS = [1, 1]

N_ESTIMATORS = 500
RF_PARAMS = {
    "n_estimators": N_ESTIMATORS,
    "class_weight": {0: 1.0, 1: 2.5},
    "max_features": "sqrt",
    "max_depth": None,
    "min_samples_leaf": 2,
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
}
HGB_PARAMS = {
    "class_weight": {0: 1.0, 1: 2.5},
    "learning_rate": 0.05,
    "max_iter": 500,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 20,
    "l2_regularization": 1.0,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 30,
    "random_state": RANDOM_STATE,
}
RF_REPORT_PARAMS = (
    "class_weight", "max_depth", "max_features", "min_samples_leaf",
    "n_estimators", "random_state",
)


def split_columns(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    return numeric, categorical


def build_rf_pipeline(X: pd.DataFrame) -> Pipeline:
    numeric, categorical = split_columns(X)
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                numeric,
            ),
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                categorical,
            ),
        ]
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(**RF_PARAMS)),
    ])


def build_hgb_pipeline(X: pd.DataFrame) -> Pipeline:
    numeric, categorical = split_columns(X)
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", numeric),
            (
                "categorical",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                ),
                categorical,
            ),
        ]
    )
    # ColumnTransformer outputs numeric columns first, then categorical.
    categorical_mask = [False] * len(numeric) + [True] * len(categorical)
    return Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            HistGradientBoostingClassifier(
                categorical_features=categorical_mask, **HGB_PARAMS
            ),
        ),
    ])


def build_ensemble(X: pd.DataFrame):
    members = [
        ("rf", build_rf_pipeline(X)),
        ("hgb", build_hgb_pipeline(X)),
    ]
    if ENSEMBLE_KIND == "voting":
        return VotingClassifier(
            estimators=members, voting="soft", weights=ENSEMBLE_WEIGHTS
        )
    if ENSEMBLE_KIND == "stacking":
        return StackingClassifier(
            estimators=members,
            final_estimator=LogisticRegression(max_iter=1000),
            stack_method="predict_proba",
            cv=5,
        )
    raise ValueError(f"Unknown ENSEMBLE_KIND: {ENSEMBLE_KIND!r}")


def build_model(name: str, X: pd.DataFrame):
    if name == "random_forest":
        return build_rf_pipeline(X)
    if name == "hist_gradient_boosting":
        return build_hgb_pipeline(X)
    if name == "ensemble":
        return build_ensemble(X)
    raise ValueError(f"Unknown model: {name!r}")


def serialize_params(name: str, model) -> str:
    if name == "random_forest":
        params = model.named_steps["classifier"].get_params()
        params = {key: params[key] for key in RF_REPORT_PARAMS}
    elif name == "hist_gradient_boosting":
        params = model.named_steps["classifier"].get_params()
    else:
        params = {
            "kind": ENSEMBLE_KIND,
            "weights": ENSEMBLE_WEIGHTS if ENSEMBLE_KIND == "voting" else None,
            "members": ["random_forest", "hist_gradient_boosting"],
            "random_forest": {k: RF_PARAMS[k] for k in RF_REPORT_PARAMS},
            "hist_gradient_boosting": HGB_PARAMS,
        }
    return json.dumps(params, sort_keys=True, default=str)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    cv = get_cv()
    print(f"Rows: {len(X):,} | features: {X.shape[1]} | cancel rate: {y.mean():.2%}")
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
    print(f"Ensemble kind: {ENSEMBLE_KIND}")

    result_rows = []
    threshold_rows = []
    test_results = {}
    fitted_models = {}

    for step, name in enumerate(MODELS, start=1):
        print(f"\n[{step}/{len(MODELS)}] {name} ...")
        model = build_model(name, X_train)
        cv_summary = cv_metrics(model, X_train, y_train, cv)

        search_started = time.perf_counter()
        oof_probability = cross_val_predict(
            model,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        threshold, oof_precision, oof_recall = choose_threshold(
            y_train, oof_probability,
            mode=THRESHOLD_MODE, target_precision=RF_HGB_THRESHOLD,
        )
        search_time = time.perf_counter() - search_started
        threshold_rows.append({
            "model": name,
            "threshold": threshold,
            "oof_precision": oof_precision,
            "oof_recall": oof_recall,
        })
        print(
            f"  OOF threshold = {threshold:.4f} | "
            f"precision = {oof_precision:.4f} | recall = {oof_recall:.4f}"
        )

        fit_started = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time = time.perf_counter() - fit_started
        metrics, prediction, probability = test_metrics(
            model, X_test, y_test, threshold
        )
        result_rows.append({
            "task": "classification",
            "model": name,
            "params": serialize_params(name, model),
            "threshold_mode": THRESHOLD_MODE,
            "threshold": threshold,
            "fit_time_s": fit_time,
            "search_time_s": search_time,
            **cv_summary,
            **metrics,
        })
        fitted_models[name] = model
        test_results[name] = {
            "pred": prediction,
            "proba": probability,
            "threshold": threshold,
        }
        print(
            f"  CV Accuracy = {cv_summary['cv_accuracy_mean']:.4f} | "
            f"test PR-AUC = {metrics['test_pr_auc']:.4f} | "
            f"test recall = {metrics['test_recall']:.4f}"
        )

    save_results(result_rows, OUTPUT_DIR / "classification_results.csv",
                 merge_key=None)
    save_table(threshold_rows, OUTPUT_DIR / "threshold_selection.csv")

    save_plots(OUTPUT_DIR, y_test, test_results,
               prefix="", display_name="", operating_points="per_result",
               title_suffix="", confusion_title="threshold",
               legend_fontsize=8, panel_width=5.0)
    save_feature_importance(
        OUTPUT_DIR, fitted_models["ensemble"], filename_prefix="ensemble",
        title="ensemble permutation importance (top 20)",
        xlabel="Mean drop in PR-AUC", kind="permutation",
        X_test=X_test, y_test=y_test,
    )

    for name, model in fitted_models.items():
        dump_model(model, OUTPUT_DIR / f"{name}_classifier.joblib", compress=3)

    ensemble_row = next(r for r in result_rows if r["model"] == "ensemble")
    ensemble_metrics = {
        "model": f"{ENSEMBLE_KIND}_ensemble_rf_hgb",
        "target": TARGET_CLASSIFICATION,
        "random_state": RANDOM_STATE,
        "hyperparameters": json.loads(ensemble_row["params"]),
        "test_size": TEST_SIZE,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "decision_threshold": {
            "mode": THRESHOLD_MODE,
            "target_precision": (
                RF_HGB_THRESHOLD if THRESHOLD_MODE == "precision_target" else None
            ),
            "value": test_results["ensemble"]["threshold"],
        },
        "test_set_performance": {
            "accuracy": ensemble_row["test_accuracy"],
            "precision": ensemble_row["test_precision"],
            "recall": ensemble_row["test_recall"],
            "f1_score": ensemble_row["test_f1"],
            "roc_auc": ensemble_row["test_roc_auc"],
            "pr_auc": ensemble_row["test_pr_auc"],
            "confusion_matrix": confusion_matrix(
                y_test, test_results["ensemble"]["pred"], labels=[0, 1]
            ).tolist(),
        },
        "cross_validation": {
            "folds": cv.n_splits,
            "metrics": {
                metric: {
                    "mean": ensemble_row[f"cv_{metric}_mean"],
                    "std": ensemble_row[f"cv_{metric}_std"],
                }
                for metric in SCORING
            },
        },
    }
    (OUTPUT_DIR / "ensemble_metrics.json").write_text(
        json.dumps(ensemble_metrics, indent=2, default=str),
        encoding="utf-8",
    )

    display_columns = [
        "model",
        "threshold",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_roc_auc",
        "test_pr_auc",
        "fit_time_s",
    ]
    print("\n=== Results (same split, same CV folds) ===")
    print(pd.DataFrame(result_rows)[display_columns].round(4).to_string(index=False))
    print(f"\nSaved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()