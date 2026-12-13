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
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import PrecisionRecallDisplay, make_scorer
from sklearn.model_selection import TunedThresholdClassifierCV  
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ARTIFACTS_DIR, RANDOM_STATE
from pipeline.data import N_SPLITS, SCORING, get_cv, load_data, split_data
from pipeline.transformers import LogTransformer

MODEL_NAME = "KNN"
PRECISION_FLOOR = 0.65
LOG_COLUMNS = ["LeadTime", "ADR"]  # right-skewed; log transform is a tuned option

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

# Grid for KNN on the single LDA column. p and feature weights are left out:
# they have no effect once there is only one feature.
LDA_GRID = {
    "classifier__n_neighbors": [21, 41, 61, 101, 151],
    "classifier__weights": ["uniform", "distance"],
    "classifier__p": [1],
    "preprocessor__log_numeric__log__apply": [True, False],
}

# GPU KNN classifier (sklearn-compatible)
class TorchKNNClassifier(ClassifierMixin, BaseEstimator):


    def __init__(
        self,
        n_neighbors: int = 5,
        weights: str = "uniform",
        p: float = 2,
        batch_size: int = 1024,
        device: str | None = None,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.p = p
        self.batch_size = batch_size
        self.device = device

    def _get_device(self) -> torch.device:
        if self.device is not None:
            return torch.device(self.device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _train_tensors(self, dev: torch.device):
        """Copy the training data to the device once and cache it."""
        key = str(dev)
        if key not in self._cache:
            self._cache[key] = (
                torch.from_numpy(self._fit_X).to(dev),
                torch.from_numpy(self._fit_y).to(dev),
            )
        return self._cache[key]

    def __getstate__(self):
        # Never pickle GPU tensors: keep only the numpy training data.
        state = dict(super().__getstate__())
        if "_cache" in state:
            state["_cache"] = {}
        return state

    def fit(self, X, y):
        if self.weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        if self.p < 1:
            raise ValueError("p must be >= 1")
        X, y = check_X_y(X, y, dtype=np.float32)
        if self.n_neighbors > len(X):
            raise ValueError("n_neighbors is larger than the number of training rows")
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.n_features_in_ = X.shape[1]
        self._fit_X = np.ascontiguousarray(X)
        self._fit_y = y_idx.astype(np.int64)
        self._cache = {}
        return self

    @staticmethod
    def _distance_weights(dist: torch.Tensor) -> torch.Tensor:
        # Same rule as sklearn: if a query has an exact match (distance 0),
        # only the exact matches vote; otherwise weight = 1 / distance.
        zero = dist == 0
        any_zero = zero.any(dim=1, keepdim=True)
        inv = 1.0 / dist.clamp_min(torch.finfo(dist.dtype).tiny)
        return torch.where(any_zero, zero.to(dist.dtype), inv)

    def predict_proba(self, X):
        check_is_fitted(self, "classes_")
        X = check_array(X, dtype=np.float32)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {X.shape[1]}"
            )
        dev = self._get_device()
        train_X, train_y = self._train_tensors(dev)
        n_classes = len(self.classes_)
        out = np.empty((len(X), n_classes), dtype=np.float64)

        with torch.no_grad():
            for start in range(0, len(X), self.batch_size):
                q = torch.from_numpy(X[start : start + self.batch_size]).to(dev)
                d = torch.cdist(
                    q, train_X, p=float(self.p),
                    compute_mode="donot_use_mm_for_euclid_dist",
                )
                dist, idx = torch.topk(d, k=self.n_neighbors, dim=1, largest=False)
                labels = train_y[idx]
                if self.weights == "distance":
                    w = self._distance_weights(dist)
                else:
                    w = torch.ones_like(dist)
                votes = torch.zeros(len(q), n_classes, device=dev, dtype=dist.dtype)
                votes.scatter_add_(1, labels, w)
                votes /= votes.sum(dim=1, keepdim=True)
                out[start : start + len(q)] = votes.cpu().numpy()
        return out

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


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
def cv_metrics(model: Pipeline, X, y, cv) -> dict:
    # n_jobs=1: the GPU is shared, so folds run one after another.
    res = cross_validate(model, X, y, cv=cv, scoring=SCORING, n_jobs=1)
    out = {}
    for name in SCORING:
        out[f"cv_{name}_mean"] = float(res[f"test_{name}"].mean())
        out[f"cv_{name}_std"] = float(res[f"test_{name}"].std())
    return out


def test_metrics(model: Pipeline, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    metrics = {
        "test_accuracy": accuracy_score(y, pred),
        "test_precision": precision_score(y, pred, zero_division=0),
        "test_recall": recall_score(y, pred, zero_division=0),
        "test_f1": f1_score(y, pred, zero_division=0),
        "test_roc_auc": roc_auc_score(y, proba),
        "test_pr_auc": average_precision_score(y, proba),
    }
    return {k: float(v) for k, v in metrics.items()}, pred, proba


def short_params(model: Pipeline) -> dict:
    knn = model.named_steps["classifier"]
    log_apply = model.named_steps["preprocessor"].named_transformers_["log_numeric"][
        "log"
    ].apply
    return {
        "n_neighbors": knn.n_neighbors,
        "weights": knn.weights,
        "p": knn.p,
        "log_transform": bool(log_apply),
        "feature_weights": model.named_steps["preprocessor"].transformer_weights,
        "lda": "lda" in model.named_steps,
    }


def save_results(rows: list[dict], path: Path) -> None:
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        old = old[old["model"] != MODEL_NAME]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False, float_format="%.4f")


def save_plots(out: Path, y_test, results: dict, threshold: float) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(5.5 * len(results), 4.5))
    for ax, (label, r) in zip(axes, results.items()):
        ConfusionMatrixDisplay.from_predictions(
            y_test, r["pred"], display_labels=["Not canceled", "Canceled"],
            ax=ax, colorbar=False,
        )
        ax.set_title(f"KNN {label} - confusion matrix (test)")
    fig.tight_layout()
    fig.savefig(out / "knn_confusion_matrices.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for label, r in results.items():
        RocCurveDisplay.from_predictions(y_test, r["proba"], name=f"KNN {label}", ax=ax)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_title("KNN ROC curve (test)")
    fig.tight_layout()
    fig.savefig(out / "knn_roc_curve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for label, r in results.items():
        PrecisionRecallDisplay.from_predictions(
            y_test, r["proba"], name=f"KNN {label}", ax=ax
        )

    # Operating points on the tuned curve
    proba = results["tuned"]["proba"]
    points = [
        ("threshold 0.50", proba > 0.5),
        (f"precision-floor threshold {threshold:.2f}", proba >= threshold),
    ]
    for name, pred in points:
        ax.scatter(
            recall_score(y_test, pred),
            precision_score(y_test, pred, zero_division=0),
            s=60, zorder=3, label=name,
        )

    rate = float(np.mean(y_test))
    ax.axhline(rate, color="k", linestyle="--", alpha=0.4,
               label=f"random guess ({rate:.2f})")
    ax.set_title("KNN precision-recall curve (test)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "knn_pr_curve.png", dpi=150)
    plt.close(fig)

def recall_at_precision_floor(y_true, y_pred) -> float:
    """Recall if precision meets the floor, otherwise 0."""
    if precision_score(y_true, y_pred, zero_division=0) < PRECISION_FLOOR:
        return 0.0
    return recall_score(y_true, y_pred, zero_division=0)

def tune(X_train, y_train, cv, param_grid: dict, use_lda: bool = False):
    """Grid search on accuracy, then pick the threshold (training data only)."""
    grid = GridSearchCV(
        build_pipeline(X_train, use_lda=use_lda),
        param_grid=param_grid,
        scoring=SCORING,
        refit="accuracy",  # the best model is still picked by accuracy
        cv=cv,
        n_jobs=1,  # GPU is shared; parallel workers would fight over it
        verbose=2,  # shows progress
    )
    t0 = time.perf_counter()
    grid.fit(X_train, y_train)
    search_time = time.perf_counter() - t0

    # Highest recall with precision >= floor
    print(f"  Tuning decision threshold (precision floor {PRECISION_FLOOR}) ...")
    t0 = time.perf_counter()
    model = TunedThresholdClassifierCV(
        grid.best_estimator_,
        scoring=make_scorer(recall_at_precision_floor),
        cv=cv,
        n_jobs=1,
    )
    model.fit(X_train, y_train)
    search_time += time.perf_counter() - t0
    return grid, model, search_time, float(model.best_threshold_)


def save_search(grid, param_grid: dict, params: dict, out: Path, prefix: str) -> None:
    keep = [
        c for c in grid.cv_results_
        if c.startswith(("param_", "mean_test_", "std_test_", "rank_test_"))
    ] + ["mean_fit_time", "mean_score_time"]
    (
        pd.DataFrame(grid.cv_results_)[keep]
        .sort_values("rank_test_accuracy")
        .to_csv(out / f"{prefix}_grid_search_results.csv", index=False)
    )
    (out / f"{prefix}_best_params.json").write_text(
        json.dumps(
            {"best_params": params, "search_space": {k: list(v) for k, v in param_grid.items()},
             "scoring": "accuracy", "cv_folds": N_SPLITS, "random_state": RANDOM_STATE},
            indent=2, default=str,
        ),
        encoding="utf-8",
    )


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
    best_params = {**short_params(grid.best_estimator_), "threshold": threshold}
    print(f"  Best params: {best_params}")
    print(f"  CV Accuracy = {tuned_cv['cv_accuracy_mean']:.4f} | test Accuracy = {tuned_test['test_accuracy']:.4f}")

    # ---------------- Tuned + LDA ----------------
    print("\n[3/3] Tuned KNN with LDA ...")
    lda_grid, lda, lda_search_time, lda_threshold = tune(
        X_train, y_train, cv, LDA_GRID, use_lda=True
    )
    lda_cv = cv_metrics(lda, X_train, y_train, cv)
    lda_test, lda_pred, lda_proba = test_metrics(lda, X_test, y_test)
    lda_params = {**short_params(lda_grid.best_estimator_), "threshold": lda_threshold}
    print(f"  Best params: {lda_params}")
    print(f"  CV Accuracy = {lda_cv['cv_accuracy_mean']:.4f} | test Accuracy = {lda_test['test_accuracy']:.4f}")

    # Save 
    rows = [
        {
            "task": "classification", "model": MODEL_NAME, "config": "baseline",
            "params": json.dumps(short_params(baseline)), "selection_metric": "",
            "fit_time_s": base_fit_time, "search_time_s": 0.0,
            **base_cv, **base_test,
        },
        {
            "task": "classification", "model": MODEL_NAME, "config": "tuned",
            "params": json.dumps(best_params),
            "selection_metric": f"accuracy (grid search), recall at precision >= {PRECISION_FLOOR} (threshold)",
            "fit_time_s": float(grid.refit_time_), "search_time_s": search_time,
            **tuned_cv, **tuned_test,
        },
        {
            "task": "classification", "model": MODEL_NAME, "config": "tuned_lda",
            "params": json.dumps(lda_params),
            "selection_metric": f"accuracy (grid search), recall at precision >= {PRECISION_FLOOR} (threshold)",
            "fit_time_s": float(lda_grid.refit_time_), "search_time_s": lda_search_time,
            **lda_cv, **lda_test,
        },
    ]
    save_results(rows, out / "knn_classification_results.csv")

    save_search(grid, FULL_GRID, best_params, out, "knn")
    save_search(lda_grid, LDA_GRID, lda_params, out, "knn_lda")
    save_plots(
        out, y_test,
        {"baseline": {"pred": base_pred, "proba": base_proba},
         "tuned": {"pred": tuned_pred, "proba": tuned_proba},
         "tuned_lda": {"pred": lda_pred, "proba": lda_proba}},
        threshold,
    )
    
    joblib.dump(tuned, out / "knn_classifier_tuned.joblib", compress=3)
    joblib.dump(lda, out / "knn_classifier_tuned_lda.joblib", compress=3)
    joblib.dump(baseline, out / "knn_classifier_baseline.joblib", compress=3) 

    print("\n=== KNN results ===")
    print(pd.DataFrame(rows)[["config", "cv_accuracy_mean", "cv_f1_mean", "test_accuracy",
                              "test_precision", "test_recall", "test_f1", "test_roc_auc",
                              "test_pr_auc", "fit_time_s"]].round(4).to_string(index=False))
    print(f"\nSaved to: {out.resolve()}")

if __name__ == "__main__":
    from pipeline.models.KNN import main as _main

    _main()