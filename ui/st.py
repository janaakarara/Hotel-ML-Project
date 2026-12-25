import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.ui_classification import show_classification
from ui.ui_clustering import show_clustering
from ui.ui_config import CLASSIFICATION_MODELS, CLUSTERING_MODELS, REGRESSION_MODELS
from ui.ui_preprocessing import show_preprocessing
from ui.ui_regression import show_regression

st.set_page_config(page_title="Hotel Cancellation Models", layout="wide")

MODEL_KEYS = {
    "Classification": "classification_model",
    "Clustering": "clustering_model",
    "Regression": "regression_model",
    "Preprocessing": "preprocessing_task",
}


def _activate(task: str) -> None:
    st.session_state["active_task"] = task
    # Clear the other expanders' radios, so picking a model there always
    # counts as a change (and therefore fires on_change) when coming back.
    for other_task, key in MODEL_KEYS.items():
        if other_task != task:
            st.session_state[key] = None


active_task = st.session_state.get("active_task", "Classification")

with st.sidebar.expander("Classification", expanded=True):
    classification_model = st.radio(
        "Model", list(CLASSIFICATION_MODELS), index=None,
        key="classification_model", label_visibility="collapsed",
        on_change=_activate, args=("Classification",),
    )

with st.sidebar.expander("Clustering", expanded=True):
    clustering_model = st.radio(
        "Model", list(CLUSTERING_MODELS), index=None,
        key="clustering_model", label_visibility="collapsed",
        on_change=_activate, args=("Clustering",),
    )

with st.sidebar.expander("Regression", expanded=True):
    regression_model = st.radio(
        "Model", list(REGRESSION_MODELS), index=None,
        key="regression_model", label_visibility="collapsed",
        on_change=_activate, args=("Regression",),
    )

with st.sidebar.expander("Preprocessing", expanded=True):
    preprocessing_task = st.radio(
        "Task", ["Classification", "Clustering", "Regression"], index=None,
        key="preprocessing_task", label_visibility="collapsed",
        on_change=_activate, args=("Preprocessing",),
    )

if active_task == "Classification":
    if classification_model is None:
        st.info("Select a model in the Classification dropdown.")
    else:
        show_classification(classification_model)
elif active_task == "Clustering":
    if clustering_model is None:
        st.info("Select a model in the Clustering dropdown.")
    else:
        show_clustering(clustering_model)
elif active_task == "Preprocessing":
    if preprocessing_task is None:
        st.info("Select a task in the Preprocessing dropdown.")
    else:
        show_preprocessing(preprocessing_task)
else:
    if regression_model is None:
        st.info("Select a model in the Regression dropdown.")
    else:
        show_regression(regression_model)
