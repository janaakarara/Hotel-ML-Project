import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.helpers import (
    metrics_table,
    show_ensemble_params,
    show_grid_search,
    show_test,
    show_tuning,
)
from ui.ui_config import CLASSIFICATION_DIR, CLASSIFICATION_MODELS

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
results_tab, curves_tab, tuning_tab, test_tab = st.tabs(["Results", "Curves", "Tuning", "Test"])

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

with test_tab:
    show_test(folder, prefix, model_name)
