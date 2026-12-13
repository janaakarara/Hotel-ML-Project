import json
from pathlib import Path

import pandas as pd
import streamlit as st

from config import ARTIFACTS_DIR

CLASSIFICATION_DIR = Path(__file__).resolve().parent / ARTIFACTS_DIR / "classification"

# Sidebar name -> (folder, file prefix)
CLASSIFICATION_MODELS = {
    "KNN": ("knn", "knn"),
    "Logistic Regression": ("logistic_regression", "logreg"),
    "Random Forest": ("random_forest", "random_forest"),
    "Hist Gradient Boosting": ("hist_gradient_boosting", "hist_gradient_boosting"),
    "RF-HGB Ensemble": ("rf_hgb_ensemble", "rf_hgb_ensemble_1.0"),
}

METRICS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-score",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
}

PARAM_NAMES = {"apply": "log_transform", "transformer_weights": "feature_weights"}
SCORE_LABELS = {"acc": "Accuracy", "pr_auc": "PR-AUC"}


def metrics_table(results: pd.DataFrame, split: str) -> pd.DataFrame:
    """One column per row of the results file, for the 'cv' or 'test' split."""
    rows = []
    for key, label in METRICS.items():
        column = f"cv_{key}_mean" if split == "cv" else f"test_{key}"
        row = {"Metric": label}
        for name in results.index:
            text = f"{results.at[name, column]:.4f}"
            if split == "cv":
                text += f" ± {results.at[name, f'cv_{key}_std']:.4f}"
            row[name.replace("_", " ").title()] = text
        if {"baseline", "tuned"} <= set(results.index):
            change = results.at["tuned", column] - results.at["baseline", column]
            row["Change"] = f"{change:+.4f}"
        rows.append(row)
    return pd.DataFrame(rows)

def show_ensemble_params(folder: Path, prefix: str, results: pd.DataFrame) -> None:
    config = json.loads((folder / f"{prefix}.json").read_text())
    params = config["hyperparameters"]

    st.subheader("Decision thresholds")
    st.dataframe(results[["threshold", "threshold_mode"]])

    st.subheader("Ensemble setup")
    st.write(f"Type: {params['kind']}, weights: {params['weights']}")

    for member in params["members"]:
        st.subheader(member.replace("_", " ").title())
        rows = [{"Parameter": k, "Value": str(v)} for k, v in params[member].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)


def show_tuning(folder: Path, prefix: str, results: pd.DataFrame) -> None:
    st.subheader("Optimization metric")
    st.write(results.at["tuned", "selection_metric"])
    st.caption("Baseline: default parameters, no search.")

    baseline_params = json.loads(results.at["baseline", "params"])
    best_params = json.loads((folder / f"{prefix}_best_params.json").read_text())["best_params"]

    st.subheader("Best parameters")
    rows = [
        {
            "Parameter": name,
            # pipeline params may be stored with a "classifier__" prefix
            "Baseline": str(baseline_params.get(name, baseline_params.get(f"classifier__{name}", "-"))),
            "Tuned": str(value),
        }
        for name, value in best_params.items()
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def show_grid_search(folder: Path, prefix: str) -> None:
    path = folder / f"{prefix}_grid_search_results.csv"
    if not path.exists():
        st.info("No grid search results for this model")
        return
    grid = pd.read_csv(path)

    # New files: mean_test_<metric> (many metrics). Old files: mean_cv_<metric> (one).
    multi = any(c.startswith("mean_test_") for c in grid.columns)
    mean_prefix = "mean_test_" if multi else "mean_cv_"
    metrics = [c.removeprefix(mean_prefix) for c in grid.columns if c.startswith(mean_prefix)]
    labels = METRICS | {"acc": "Accuracy"}

    st.subheader("Grid search results")

    metric = metrics[0]
    if len(metrics) > 1:
        metric = st.selectbox(
            "Rank by",
            metrics,
            index=metrics.index("f1") if "f1" in metrics else 0,
            format_func=lambda m: labels.get(m, m),
            key=f"rank_by_{prefix}",
        )
    score = labels.get(metric, metric)

    rank_col = f"rank_test_{metric}" if multi else "rank_test_score"
    std_col = f"std_test_{metric}" if multi else f"std_cv_{metric}"

    table = pd.DataFrame({"Rank": grid[rank_col]})
    for col in grid.columns:
        if col.startswith("param_"):
            name = col.split("__")[-1].removeprefix("param_")
            # an empty cell means the parameter was None (e.g. max_depth)
            table[PARAM_NAMES.get(name, name)] = grid[col].map(
                lambda v: "None" if pd.isna(v) else f"{v:g}" if isinstance(v, float) else str(v)
            )
    for m in metrics:
        table[f"Mean CV {labels.get(m, m)}"] = grid[mean_prefix + m].round(4)
    table[f"Std CV {score}"] = grid[std_col].round(4)
    table["Fit time (s)"] = grid["mean_fit_time"].round(2)

    st.caption(f"{len(grid)} combinations tried, ranked by mean CV {score}.")
    st.dataframe(table.sort_values("Rank"), hide_index=True)


st.set_page_config(page_title="Hotel Cancellation Models", layout="wide")

with st.sidebar.expander("Classification", expanded=True):
    model_name = st.radio("Model", list(CLASSIFICATION_MODELS), label_visibility="collapsed")

with st.sidebar.expander("Clustering", expanded=True):
    pass

with st.sidebar.expander("Regression", expanded=True):
    pass

folder_name, prefix = CLASSIFICATION_MODELS[model_name]
folder = CLASSIFICATION_DIR / folder_name
results = pd.read_csv(folder / f"{prefix}_classification_results.csv")
# the ensemble file compares models; the others compare baseline vs tuned
comparison = "config" not in results.columns
results = results.set_index("model" if comparison else "config")

st.title(model_name)
results_tab, curves_tab, tuning_tab = st.tabs(["Results", "Curves", "Tuning"])

with results_tab:
    st.subheader("Cross-validation (mean ± std)")
    st.dataframe(metrics_table(results, "cv"), hide_index=True)
    st.subheader("Test set")
    st.dataframe(metrics_table(results, "test"), hide_index=True)

with curves_tab:
    left, right = st.columns(2)
    left.subheader("ROC curve")
    left.image(str(folder / f"{prefix}_roc_curve.png"))
    right.subheader("Precision-Recall curve")
    right.image(str(folder / f"{prefix}_pr_curve.png"))
    st.subheader("Confusion matrices")
    st.image(str(folder / f"{prefix}_confusion_matrices.png"))
    importance = folder / f"{prefix}_feature_importance.csv"
    if importance.exists():
        st.subheader("Feature importance")
        table = pd.read_csv(importance).sort_values("importance", ascending=False)
        st.dataframe(table, hide_index=True)

with tuning_tab:
    if comparison:
        show_ensemble_params(folder, prefix, results)
    else:
        show_tuning(folder, prefix, results)
        show_grid_search(folder, prefix)