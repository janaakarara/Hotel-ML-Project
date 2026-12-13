from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ARTIFACTS_DIR, RANDOM_STATE, TARGET_CLASSIFICATION
from pipeline.data import SCORING, get_cv, load_data, split_data

MODEL_NAME = "RandomForest"
OUTPUT_DIR = ROOT / ARTIFACTS_DIR / "classification" / "random_forest_3.0"
N_ESTIMATORS = 500
TEST_SIZE = 0.20
THRESHOLD_MODE = "equal"
TARGET_PRECISION = 0.75

TUNED_PARAMS = {
    "class_weight": {0: 1.0, 1: 2.5},
    "max_features": "sqrt",
    "max_depth": None,
    "min_samples_leaf": 2,
    "n_jobs": -1,
    "verbose": 0,
    "bootstrap": True,
    "oob_score": True,
}
FOREST_PARAM_NAMES = (
    "bootstrap",
    "ccp_alpha",
    "class_weight",
    "criterion",
    "max_depth",
    "max_features",
    "max_leaf_nodes",
    "max_samples",
    "min_impurity_decrease",
    "min_samples_leaf",
    "min_samples_split",
    "min_weight_fraction_leaf",
    "monotonic_cst",
    "n_estimators",
    "oob_score",
    "random_state",
    "warm_start",
)

GRID_REFIT_METRIC = "f1"  # must be a key in SCORING
PARAM_GRID = {
    "classifier__min_samples_leaf": [1, 2, 4],
    "classifier__max_depth": [None, 20],
    "classifier__max_features": ["sqrt", "log2"],
    "classifier__class_weight": [
        {0: 1.0, 1: 1.5},
        {0: 1.0, 1: 2.5},
        {0: 1.0, 1: 4.0},
    ],
}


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
        classifier_params.update(
            n_jobs=1,
            class_weight="balanced",
            verbose=2,
        )
    elif config == "tuned":
        classifier_params.update(TUNED_PARAMS)
    else:
        raise ValueError(f"Unknown Random Forest config: {config!r}")

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(**classifier_params)),
    ])


def serialize_params(model: Pipeline) -> str:
    classifier_params = model.named_steps["classifier"].get_params()
    model_params = {
        name: classifier_params[name] for name in FOREST_PARAM_NAMES
    }
    return json.dumps(model_params, sort_keys=True, default=str)


def cv_metrics(model: Pipeline, X, y, cv) -> tuple[dict, list[dict]]:
    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=SCORING,
        n_jobs=1,
        return_train_score=False,
    )
    summary = {}
    history = []
    for metric_name in SCORING:
        fold_scores = scores[f"test_{metric_name}"]
        summary[f"cv_{metric_name}_mean"] = float(fold_scores.mean())
        summary[f"cv_{metric_name}_std"] = float(fold_scores.std())
    for fold_index in range(len(scores["test_accuracy"])):
        history.append({
            "fold": fold_index + 1,
            "fit_time_s": float(scores["fit_time"][fold_index]),
            "score_time_s": float(scores["score_time"][fold_index]),
            **{
                f"cv_{metric_name}": float(
                    scores[f"test_{metric_name}"][fold_index]
                )
                for metric_name in SCORING
            },
        })
    return summary, history


def oob_metrics(model: Pipeline, y_train, threshold: float = 0.5) -> dict:
    """Out-of-bag metrics for a fitted forest (requires oob_score=True)."""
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


def test_metrics(model: Pipeline, X, y, threshold: float):
    probability = model.predict_proba(X)[:, 1]
    prediction = (probability >= threshold).astype(int)
    metrics = {
        "test_accuracy": accuracy_score(y, prediction),
        "test_precision": precision_score(y, prediction, zero_division=0),
        "test_recall": recall_score(y, prediction, zero_division=0),
        "test_f1": f1_score(y, prediction, zero_division=0),
        "test_roc_auc": roc_auc_score(y, probability),
        "test_pr_auc": average_precision_score(y, probability),
    }
    return {name: float(value) for name, value in metrics.items()}, prediction, probability


def choose_threshold(y_true, probability) -> tuple[float, float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    precision, recall = precision[:-1], recall[:-1]

    if THRESHOLD_MODE == "equal":
        index = int(np.argmin(np.abs(precision - recall)))
    elif THRESHOLD_MODE == "precision_target":
        eligible = np.flatnonzero(precision >= TARGET_PRECISION)
        index = int(eligible[0]) if len(eligible) else int(np.argmax(precision))
    else:
        raise ValueError(f"Unknown THRESHOLD_MODE: {THRESHOLD_MODE!r}")

    return (
        float(thresholds[index]),
        float(precision[index]),
        float(recall[index]),
    )


def run_grid_search(X_train, y_train, cv, path: Path) -> GridSearchCV:
    search = GridSearchCV(
        build_pipeline(X_train, "tuned"),
        param_grid=PARAM_GRID,
        scoring=SCORING,
        refit=GRID_REFIT_METRIC,
        cv=cv,
        n_jobs=1,  # the forest already uses n_jobs=-1
        return_train_score=False,
        verbose=1,
    )
    search.fit(X_train, y_train)

    table = pd.DataFrame(search.cv_results_)
    table["params"] = table["params"].apply(
        lambda p: json.dumps(p, sort_keys=True, default=str)
    )
    for column in table.columns:
        if column.startswith("param_"):
            table[column] = table[column].astype(str)
    table = table.sort_values(f"rank_test_{GRID_REFIT_METRIC}").reset_index(drop=True)
    table.to_csv(path, index=False, float_format="%.6f")

    print(
        f"  Best grid {GRID_REFIT_METRIC} = {search.best_score_:.4f} | "
        f"params = {search.best_params_}"
    )
    return search


def save_results(rows: list[dict], path: Path) -> None:
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        old = old[old["model"] != MODEL_NAME]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False, float_format="%.4f")


def save_cv_history(rows: list[dict], path: Path) -> None:
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6f")


def save_plots(out: Path, y_test, results: dict, threshold: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (label, result) in zip(axes, results.items()):
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            result["pred"],
            display_labels=["Not canceled", "Canceled"],
            ax=ax,
            colorbar=False,
        )
        ax.set_title(f"Random Forest {label} - confusion matrix")
    fig.tight_layout()
    fig.savefig(out / "random_forest_confusion_matrices.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for label, result in results.items():
        RocCurveDisplay.from_predictions(
            y_test, result["proba"], name=f"Random Forest {label}", ax=ax
        )
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_title("Random Forest ROC curve")
    fig.tight_layout()
    fig.savefig(out / "random_forest_roc_curve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for label, result in results.items():
        PrecisionRecallDisplay.from_predictions(
            y_test, result["proba"], name=f"Random Forest {label}", ax=ax
        )
    tuned_probability = results["tuned"]["proba"]
    threshold_points = [
        ("threshold 0.50", tuned_probability >= 0.5),
        (f"{THRESHOLD_MODE} threshold {threshold:.2f}", tuned_probability >= threshold),
    ]
    for label, prediction in threshold_points:
        ax.scatter(
            recall_score(y_test, prediction),
            precision_score(y_test, prediction, zero_division=0),
            s=60,
            zorder=3,
            label=label,
        )
    cancellation_rate = float(np.mean(y_test))
    ax.axhline(
        cancellation_rate,
        color="k",
        linestyle="--",
        alpha=0.4,
        label=f"random guess ({cancellation_rate:.2f})",
    )
    ax.set_title("Random Forest precision-recall curve")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "random_forest_pr_curve.png", dpi=150)
    plt.close(fig)


def save_feature_importance(
    out: Path, model: Pipeline, config: str
) -> None:
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    importances = classifier.feature_importances_
    feature_names = preprocessor.get_feature_names_out()
    table = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .assign(feature=lambda frame: frame["feature"].str.replace(
            r"^(numeric|categorical)__", "", regex=True
        ))
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    table.to_csv(out / f"random_forest_{config}_feature_importance.csv", index=False)
    plot_data = table.head(20).sort_values("importance")
    fig, ax = plt.subplots(figsize=(10, max(6, 0.35 * len(plot_data))))
    ax.barh(plot_data["feature"], plot_data["importance"], color="steelblue")
    ax.set_title(f"Random Forest {config} feature importance (top 20)")
    ax.set_xlabel("Mean decrease in impurity")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(
        out / f"random_forest_{config}_feature_importance.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    cv = get_cv()
    print(f"Rows: {len(X):,} | features: {X.shape[1]} | cancel rate: {y.mean():.2%}")
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")

    history_rows = []
    result_rows = []
    test_results = {}
    fitted_models = {}
    tuned_threshold = 0.5
    tuned_search_time = 0.0

    for config in ("baseline", "tuned"):
        print(f"\n[{1 if config == 'baseline' else 2}/2] Random Forest {config} ...")
        model = build_pipeline(X_train, config)
        cv_summary, fold_history = cv_metrics(model, X_train, y_train, cv)
        for row in fold_history:
            history_rows.append({
                "model": MODEL_NAME,
                "config": config,
                "phase": "cross_validation",
                **row,
            })

        if config == "tuned":
            search_started = time.perf_counter()
            oof_probability = cross_val_predict(
                model,
                X_train,
                y_train,
                cv=cv,
                method="predict_proba",
                n_jobs=-1,
            )[:, 1]
            tuned_threshold, oof_precision, oof_recall = choose_threshold(
                y_train, oof_probability
            )
            tuned_search_time = time.perf_counter() - search_started
            history_rows.append({
                "model": MODEL_NAME,
                "config": config,
                "phase": "threshold_selection",
                "fold": "",
                "threshold": tuned_threshold,
                "precision": oof_precision,
                "recall": oof_recall,
            })
            print(
                f"  OOF threshold = {tuned_threshold:.4f} | "
                f"precision = {oof_precision:.4f} | recall = {oof_recall:.4f}"
            )

        fit_started = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time = time.perf_counter() - fit_started
        threshold = 0.5 if config == "baseline" else tuned_threshold

        # OOB metrics: tuned config only (oob_score=True lives in TUNED_PARAMS)
        oob = oob_metrics(model, y_train, threshold) if config == "tuned" else {}

        metrics, prediction, probability = test_metrics(
            model, X_test, y_test, threshold
        )
        params = serialize_params(model)
        for row in history_rows:
            if row["config"] == config:
                row["params"] = params
        result_rows.append({
            "task": "classification",
            "model": MODEL_NAME,
            "config": config,
            "params": params,
            "selection_metric": (
                ""
                if config == "baseline"
                else f"preconfigured tuned parameters; {THRESHOLD_MODE} threshold on OOF predictions"
            ),
            "fit_time_s": fit_time,
            "search_time_s": tuned_search_time if config == "tuned" else 0.0,
            **cv_summary,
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

    print("\nRandom Forest grid search ...")
    run_grid_search(
        X_train,
        y_train,
        cv,
        OUTPUT_DIR / "random_forest_gridsearch_results.csv",
    )

    save_results(
        result_rows,
        OUTPUT_DIR / "random_forest_classification_results.csv",
    )
    save_cv_history(
        history_rows,
        OUTPUT_DIR / "random_forest_cv_history.csv",
    )
    (OUTPUT_DIR / "random_forest_best_params.json").write_text(
        json.dumps(
            {
                "best_params": json.loads(result_rows[1]["params"]),
                "decision_threshold": tuned_threshold,
                "threshold_mode": THRESHOLD_MODE,
                "target_precision": (
                    TARGET_PRECISION
                    if THRESHOLD_MODE == "precision_target"
                    else None
                ),
                "cv_folds": cv.n_splits,
                "test_size": TEST_SIZE,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    save_plots(OUTPUT_DIR, y_test, test_results, tuned_threshold)
    save_feature_importance(
        OUTPUT_DIR, fitted_models["baseline"], "baseline"
    )
    save_feature_importance(
        OUTPUT_DIR, fitted_models["tuned"], "tuned"
    )

    baseline_path = OUTPUT_DIR / "random_forest_classifier_baseline.joblib"
    tuned_path = OUTPUT_DIR / "random_forest_classifier.joblib"
    joblib.dump(fitted_models["baseline"], baseline_path, compress=3)
    joblib.dump(fitted_models["tuned"], tuned_path, compress=3)

    # Keep the existing app artifact paths while adopting KNN's result layout.
    baseline_legacy_dir = ROOT / ARTIFACTS_DIR / "classification" / "randomforest"
    tuned_legacy_dir = (
        ROOT / ARTIFACTS_DIR / "classification" / "Randomforrestoptimized"
    )
    baseline_legacy_dir.mkdir(parents=True, exist_ok=True)
    tuned_legacy_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        fitted_models["baseline"],
        baseline_legacy_dir / "random_forest_classifier1.0.joblib",
        compress=3,
    )
    joblib.dump(
        fitted_models["tuned"],
        tuned_legacy_dir / "random_forest_classifier_optimized_0.3.joblib",
        compress=3,
    )
    tuned_metrics = {
        "model": "RandomForestClassifier",
        "target": TARGET_CLASSIFICATION,
        "random_state": RANDOM_STATE,
        "hyperparameters": json.loads(result_rows[1]["params"]),
        "test_size": TEST_SIZE,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "decision_threshold": {
            "mode": THRESHOLD_MODE,
            "target_precision": (
                TARGET_PRECISION if THRESHOLD_MODE == "precision_target" else None
            ),
            "value": tuned_threshold,
        },
        "test_set_performance": {
            "accuracy": result_rows[1]["test_accuracy"],
            "precision": result_rows[1]["test_precision"],
            "recall": result_rows[1]["test_recall"],
            "f1_score": result_rows[1]["test_f1"],
            "roc_auc": result_rows[1]["test_roc_auc"],
            "pr_auc": result_rows[1]["test_pr_auc"],
            "confusion_matrix": confusion_matrix(
                y_test, test_results["tuned"]["pred"], labels=[0, 1]
            ).tolist(),
        },
        "oob_performance": {
            name: value
            for name, value in result_rows[1].items()
            if name.startswith("oob_")
        },
        "cross_validation": {
            "folds": cv.n_splits,
            "metrics": {
                name: {
                    "mean": result_rows[1][f"cv_{name}_mean"],
                    "std": result_rows[1][f"cv_{name}_std"],
                }
                for name in SCORING
            },
        },
    }
    (tuned_legacy_dir / "random_forest_classifier_optimized_0.3_metrics.json").write_text(
        json.dumps(tuned_metrics, indent=2, default=str),
        encoding="utf-8",
    )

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
