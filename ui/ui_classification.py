import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
CLASSIFICATION_ROOT = ROOT / "classification"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(CLASSIFICATION_ROOT) not in sys.path:
    sys.path.insert(0, str(CLASSIFICATION_ROOT))

from ui.helpers import (  # noqa: E402
    metrics_table,
    show_ensemble_params,
    show_grid_search,
    show_test,
    show_tuning,
)
from ui.ui_config import CLASSIFICATION_DIR, CLASSIFICATION_MODELS  # noqa: E402


def show_classification(model_name: str) -> None:
    folder_name, prefix = CLASSIFICATION_MODELS[model_name]
    folder = CLASSIFICATION_DIR / folder_name
    results_path = folder / f"{prefix}_classification_results.csv"

    st.title(model_name)
    if not results_path.exists():
        st.info(
            f"No saved artifacts for {model_name} yet "
            f"(missing folder: {folder_name}/). Train it in the classification "
            "folder first — its Results, Curves, Tuning and Test pages need them."
        )
        return

    results = pd.read_csv(results_path)
    results = results.set_index("config")

    results_tab, curves_tab, importance_tab, tuning_tab, test_tab = st.tabs(
        ["Results", "Curves", "Importance", "Tuning", "Test"]
    )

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

    with importance_tab:
        # Files are saved per config, e.g. knn_baseline_feature_importance.csv
        for importance in sorted(folder.glob(f"{prefix}_*_feature_importance.csv")):
            config = importance.name.removeprefix(f"{prefix}_").removesuffix(
                "_feature_importance.csv"
            )
            st.subheader(f"Feature importance ({config})")
            plot = folder / f"{prefix}_{config}_feature_importance.png"
            if plot.exists():
                st.image(str(plot))
            table = pd.read_csv(importance).sort_values("importance", ascending=False)
            st.dataframe(table, hide_index=True)

    with tuning_tab:
        if model_name == "RF-HGB Ensemble":
            show_ensemble_params(folder, prefix, results)
        else:
            show_tuning(folder, prefix, results)
            show_grid_search(folder, prefix)

    with test_tab:
        show_test(folder, prefix, model_name)
