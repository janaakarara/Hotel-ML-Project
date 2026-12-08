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
    "Random Forest": ("random_forest_2.0", "random_forest"),
    "MLP": ("mlp", "mlp"),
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
    """Baseline vs tuned table for the 'cv' or 'test' split."""
    rows = []
    for key, label in METRICS.items():
        column = f"cv_{key}_mean" if split == "cv" else f"test_{key}"
        row = {"Metric": label}
        for config in ("baseline", "tuned"):
            text = f"{results.at[config, column]:.4f}"
            if split == "cv":
                text += f" ± {results.at[config, f'cv_{key}_std']:.4f}"
            row[config.title()] = text
        change = results.at["tuned", column] - results.at["baseline", column]
        row["Change"] = f"{change:+.4f}"
        rows.append(row)
    return pd.DataFrame(rows)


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
    mean_col = next(c for c in grid.columns if c.startswith("mean_cv_"))
    std_col = mean_col.replace("mean_", "std_", 1)
    score = SCORE_LABELS.get(mean_col.removeprefix("mean_cv_"), mean_col)

    table = pd.DataFrame({"Rank": grid["rank_test_score"]})
    for col in grid.columns:
        if col.startswith("param_"):
            name = col.split("__")[-1].removeprefix("param_")
            table[PARAM_NAMES.get(name, name)] = grid[col]
    table[f"Mean CV {score}"] = grid[mean_col].round(4)
    table[f"Std CV {score}"] = grid[std_col].round(4)
    table["Fit time (s)"] = grid["mean_fit_time"].round(2)

    st.subheader("Grid search results")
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
results = pd.read_csv(folder / f"{prefix}_classification_results.csv").set_index("config")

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

with tuning_tab:
    show_tuning(folder, prefix, results)
    show_grid_search(folder, prefix)