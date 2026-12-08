from pathlib import Path
import sys
import pandas as pd
import streamlit as st
import json

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))

from config import ARTIFACTS_DIR

CLASSIFICATION_DIR = ROOT / ARTIFACTS_DIR / "classification"

# Sidebar name -> (folder, file prefix)
CLASSIFICATION_MODELS = {
    "KNN": ("knn", "knn"),
    "Logistic Regression": ("logistic_regression", "logreg"),
    "Random Forest": ("random_forest_2.0", "random_forest"), 
    "MLP": ("mlp", "mlp"),
}

REGRESSION_MODELS = {
    
}

CLUSTERING_MODELS = {
    
}

METRICS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-score",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
}


def metrics_table(results: pd.DataFrame, split: str) -> pd.DataFrame:
    """Build a baseline vs tuned table for the 'cv' or 'test' split."""
    rows = []
    for key, label in METRICS.items():
        column = f"cv_{key}_mean" if split == "cv" else f"test_{key}"
        if column not in results.columns:
            continue

        row = {"Metric": label}
        for config in ("baseline", "tuned"):
            value = results.at[config, column]
            text = f"{value:.4f}"
            if split == "cv":
                text += f" ± {results.at[config, f'cv_{key}_std']:.4f}"
            row[config.title()] = text

        change = results.at["tuned", column] - results.at["baseline", column]
        row["Change"] = f"{change:+.4f}"
        rows.append(row)
    return pd.DataFrame(rows)


def show_results(folder: Path, prefix: str) -> None:
    path = folder / f"{prefix}_classification_results.csv"
    if not path.exists():
        st.warning(f"File not found: {path.name}. Run the training script first.")
        return

    results = pd.read_csv(path).set_index("config")
    missing = {"baseline", "tuned"} - set(results.index)
    if missing:
        st.warning(f"{path.name} has no row for: {', '.join(sorted(missing))}")
        return

    st.subheader("Cross-validation (mean ± std)")
    st.dataframe(metrics_table(results, "cv"), hide_index=True)

    st.subheader("Test set")
    st.dataframe(metrics_table(results, "test"), hide_index=True)


def show_image(path: Path, title: str) -> None:
    st.subheader(title)
    if path.exists():
        st.image(str(path))
    else:
        st.warning(f"File not found: {path.name}")


def show_curves(folder: Path, prefix: str) -> None:
    left, right = st.columns(2)
    with left:
        show_image(folder / f"{prefix}_roc_curve.png", "ROC curve")
    with right:
        show_image(folder / f"{prefix}_pr_curve.png", "Precision-Recall curve")

    show_image(folder / f"{prefix}_confusion_matrices.png", "Confusion matrices")

def format_param(value) -> str:
    if isinstance(value, dict):
        return json.dumps(value)
    return str(value)


def show_tuning(folder: Path, prefix: str) -> None:
    path = folder / f"{prefix}_classification_results.csv"
    if not path.exists():
        st.warning(f"File not found: {path.name}. Run the training script first.")
        return

    results = pd.read_csv(path).set_index("config")

    st.subheader("Optimization metric")
    metric = results.at["tuned", "selection_metric"]
    st.write(metric if isinstance(metric, str) else "Not recorded")
    st.caption("Baseline: default parameters, no search.")

    baseline = json.loads(results.at["baseline", "params"])
    tuned = json.loads(results.at["tuned", "params"])

    st.subheader("Best parameters")
    names = list(dict.fromkeys([*baseline, *tuned]))  # keep order, no duplicates
    rows = [
        {
            "Parameter": name,
            "Baseline": format_param(baseline[name]) if name in baseline else "-",
            "Tuned": format_param(tuned[name]) if name in tuned else "-",
        }
        for name in names
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True)

PARAM_NAMES = {"apply": "log_transform", "transformer_weights": "feature_weights"}
SCORE_LABELS = {"acc": "Accuracy", "pr_auc": "PR-AUC"}


def show_grid_search(folder: Path, prefix: str) -> None:
    st.subheader("Grid search results")
    path = folder / f"{prefix}_grid_search_results.csv"
    if not path.exists():
        st.warning(f"File not found: {path.name}")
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

    st.caption(f"{len(grid)} combinations tried, ranked by mean CV {score}.")
    st.dataframe(table.sort_values("Rank"), hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Hotel Cancellation Models", layout="wide")

    with st.sidebar.expander("Classification", expanded=True):
        model_name = st.radio("Model", list(CLASSIFICATION_MODELS), label_visibility="collapsed")
    folder_name, prefix = CLASSIFICATION_MODELS[model_name]
    folder = CLASSIFICATION_DIR / folder_name
    st.title(model_name)
    results_tab, curves_tab, tuning_tab = st.tabs(["Results", "Curves", "Tuning"])
    with results_tab:
        show_results(folder, prefix)
    with curves_tab:
        show_curves(folder, prefix)
    with tuning_tab:
        show_tuning(folder, prefix)
        show_grid_search(folder, prefix)

    with st.sidebar.expander("Clustering", expanded=False):
        pass
    with st.sidebar.expander("Regression", expanded=False):
        pass

main()