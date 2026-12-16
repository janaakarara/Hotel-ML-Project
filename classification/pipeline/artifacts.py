from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV

from config import RANDOM_STATE


def save_results(rows, path: Path, *, merge_key="model", merge_values=None,
                 float_format="%.4f") -> None:
    new = pd.DataFrame(rows)
    if merge_key is not None and path.exists():
        old = pd.read_csv(path)
        if merge_key == "model":
            old = old[old["model"] != merge_values]
            new = pd.concat([old, new], ignore_index=True)
        elif merge_key == "config":
            old = old[~old["config"].isin(new["config"])]
            new = pd.concat([new, old], ignore_index=True)
    new.to_csv(path, index=False, float_format=float_format)


def save_table(rows, path: Path, float_format="%.6f") -> None:
    pd.DataFrame(rows).to_csv(path, index=False, float_format=float_format)


def save_best_params(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )


def save_grid_results(grid, path: Path, *, rank_metric, float_format=None,
                      stringify_params=False, extra_columns=(),
                      param_labelers=None, keep_all=False) -> None:
    table = pd.DataFrame(grid.cv_results_)
    if stringify_params:
        table["params"] = table["params"].apply(
            lambda p: json.dumps(p, sort_keys=True, default=str)
        )
        for column in table.columns:
            if column.startswith("param_"):
                table[column] = table[column].astype(str)
    if param_labelers:
        for column, labeler in param_labelers.items():
            table[column] = [labeler(v) for v in table[column]]
    if keep_all:
        out_table = table
    else:
        keep = [
            c for c in table.columns
            if c.startswith(("param_", "mean_test_", "std_test_", "rank_test_"))
        ] + list(extra_columns)
        out_table = table[keep]
    (
        out_table.sort_values(f"rank_test_{rank_metric}")
        .to_csv(path, index=False, float_format=float_format)
    )


def run_grid_search(estimator, param_grid, X, y, *, cv, scoring, refit,
                    n_jobs=1, verbose=1, path=None, rank_metric=None,
                    float_format=None, stringify_params=False,
                    extra_columns=(), param_labelers=None, keep_all=False,
                    print_best=False) -> GridSearchCV:
    search = GridSearchCV(
        estimator,
        param_grid=param_grid,
        scoring=scoring,
        refit=refit,
        cv=cv,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    search.fit(X, y)
    if print_best:
        print(
            f"  Best grid {refit} = {search.best_score_:.4f} | "
            f"params = {search.best_params_}"
        )
    if path is not None:
        save_grid_results(
            search, path, rank_metric=rank_metric or refit,
            float_format=float_format, stringify_params=stringify_params,
            extra_columns=extra_columns, param_labelers=param_labelers,
            keep_all=keep_all,
        )
    return search


def _save_plot(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_plots(out: Path, y_test, results: dict, *, prefix: str,
               display_name: str, threshold=None,
               operating_points="per_result", threshold_label="threshold",
               title_suffix=" (test)", confusion_title="model",
               legend_fontsize=None, panel_width=5.5, strict_half=False) -> None:
    stem = f"{prefix}_" if prefix else ""
    name_prefix = f"{display_name} " if display_name else ""

    fig, axes = plt.subplots(
        1, len(results), figsize=(panel_width * len(results), 4.5), squeeze=False
    )
    for ax, (label, r) in zip(axes[0], results.items()):
        ConfusionMatrixDisplay.from_predictions(
            y_test, r["pred"], display_labels=["Not canceled", "Canceled"],
            ax=ax, colorbar=False,
        )
        if confusion_title == "threshold":
            ax.set_title(f"{label}\nthreshold {r['threshold']:.2f}")
        else:
            ax.set_title(f"{name_prefix}{label} - confusion matrix{title_suffix}")
    _save_plot(fig, out / f"{stem}confusion_matrices.png")

    curve_plots = [
        ("roc", RocCurveDisplay, f"{name_prefix}ROC curve{title_suffix}", (6, 5)),
        ("pr", PrecisionRecallDisplay, f"{name_prefix}Precision-recall curve{title_suffix}", (7, 5.5)),
    ]
    for suffix, display, title, figsize in curve_plots:
        fig, ax = plt.subplots(figsize=figsize)
        for label, r in results.items():
            display.from_predictions(y_test, r["proba"], name=f"{name_prefix}{label}", ax=ax)
        if suffix == "roc":
            ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
        else:
            if operating_points == "tuned":
                proba = results["tuned"]["proba"]
                half_pred = proba > 0.5 if strict_half else proba >= 0.5
                points = [
                    ("threshold 0.50", half_pred),
                    (f"{threshold_label} threshold {threshold:.2f}", proba >= threshold),
                ]
            else:  # per_result: each result at its own chosen threshold
                points = [
                    (f"{label} threshold {r['threshold']:.2f}", r["pred"])
                    for label, r in results.items()
                ]
            for point_label, prediction in points:
                ax.scatter(
                    recall_score(y_test, prediction),
                    precision_score(y_test, prediction, zero_division=0),
                    s=60, zorder=3, label=point_label,
                )
            rate = float(np.mean(y_test))
            ax.axhline(rate, color="k", linestyle="--", alpha=0.4,
                       label=f"random guess ({rate:.2f})")
            if legend_fontsize is not None:
                ax.legend(loc="upper right", fontsize=legend_fontsize)
            else:
                ax.legend(loc="upper right")
        ax.set_title(title)
        _save_plot(fig, out / f"{stem}{suffix}_curve.png")


def save_feature_importance(out: Path, model, *, filename_prefix: str,
                            title: str, xlabel: str, kind="impurity",
                            X_test=None, y_test=None, n_jobs=-1) -> None:
    if kind == "permutation":
        result = permutation_importance(
            model, X_test, y_test, scoring="average_precision",
            n_repeats=5, random_state=RANDOM_STATE, n_jobs=n_jobs,
        )
        table = pd.DataFrame({
            "feature": X_test.columns,
            "importance": result.importances_mean,
            "importance_std": result.importances_std,
        })
    else:  # impurity-based, from the fitted classifier
        preprocessor = model.named_steps["preprocessor"]
        classifier = model.named_steps["classifier"]
        table = pd.DataFrame({
            "feature": preprocessor.get_feature_names_out(),
            "importance": classifier.feature_importances_,
        }).assign(
            feature=lambda frame: frame["feature"].str.replace(
                r"^(numeric|categorical)__", "", regex=True
            )
        )
    table = table.sort_values("importance", ascending=False).reset_index(drop=True)
    table.to_csv(out / f"{filename_prefix}_feature_importance.csv", index=False)

    plot_data = table.head(20).sort_values("importance")
    fig, ax = plt.subplots(figsize=(10, max(6, 0.35 * len(plot_data))))
    ax.barh(plot_data["feature"], plot_data["importance"], color="steelblue")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out / f"{filename_prefix}_feature_importance.png",
                dpi=150, bbox_inches="tight")
    plt.close(fig)


def dump_model(model, path: Path, compress=3) -> None:
    joblib.dump(model, path, compress=compress)


def short_params(model, names=None, extra=None) -> dict:

    clf = model.named_steps["classifier"]
    params = {name: getattr(clf, name) for name in names} if names else {}
    if extra:
        params.update(extra)
    return params


def knn_preprocessing_summary(model) -> dict:
    preprocessor = model.named_steps["preprocessor"]
    log_apply = preprocessor.named_transformers_["log_numeric"].named_steps["log"].apply
    return {
        "log_transform": bool(log_apply),
        "feature_weights": preprocessor.transformer_weights,
        "lda": "lda" in model.named_steps,
    }


def logreg_preprocessing_summary(model) -> dict:
    fitted = model.named_steps["preprocessor"].named_transformers_
    steps = fitted["log_numeric"].named_steps
    spline = steps["spline"]
    interactions = fitted["interactions"]
    if interactions == "drop":
        interaction_kind = "off"
    else:
        base_columns = interactions.named_steps["base"].transformers[0][2]
        interaction_kind = "expanded" if "PreviousCancellations" in base_columns else "standard"
    return {
        "log_transform": bool(steps["log"].apply),
        "spline_knots": None if spline == "passthrough" else spline.n_knots,
        "target_smooth": fitted["target"].named_steps["encode"].smooth,
        "numeric_scaler": type(fitted["numeric"].named_steps["scale"]).__name__,
        "interactions": interaction_kind,
    }
