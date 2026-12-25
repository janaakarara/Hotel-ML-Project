import ast
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.tree._tree import NODE_DTYPE, Tree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.ui_config import (  # noqa: E402
    CLUSTERING_DIR,
    REGRESSION_ARTIFACTS,
    REGRESSION_DIR,
    REGRESSION_MODELS,
    REGRESSION_OUT,
)

# Same inputs the regression pipelines were trained on (src/features/engineering.py)
NUMERIC = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
    "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled",
]
CATEGORICAL = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "DepositType", "Agent", "CustomerType",
]
INPUTS = NUMERIC + CATEGORICAL + ["Company"]
# The 8 columns the saved pipeline drops/excludes (leakage/future, see
# src/features/engineering.py) — still asked for, so the form collects the
# whole raw booking (all 30 columns except the ADR target).
DROPPED = [
    "ReservationStatus", "ReservationStatusDate", "IsCanceled", "AssignedRoomType",
    "BookingChanges", "DaysInWaitingList", "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]
RAW_INPUTS = INPUTS + DROPPED
MONTHS = [
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December",
]
VERSION_FILES = {
    "baseline": "{prefix}_baseline.joblib",
    "tuned": "{prefix}_tuned.joblib",
    "tuned (PCA)": "{prefix}_pca.joblib",
}


class _OldTree:
    """Placeholder for a pre-1.10 sklearn Tree while unpickling.

    sklearn 1.10 widened Tree: its constructor takes a 4th argument
    (n_categories) and its nodes table gained left_cat_bitset/split_kind
    columns, so a 1.9.1-saved tree fails with "cinit() takes exactly 4
    positional arguments (3 given)". The placeholder just records the
    constructor args and state so _adapt_old_tree can rebuild a real
    1.10 Tree with the same splits/values -- no retraining needed.
    """

    def __init__(self, *args):
        self.args = args

    def __setstate__(self, state):
        self.state = state


def _adapt_old_tree(shim: _OldTree) -> Tree:
    n_features = shim.args[0]
    n_classes = np.asarray(shim.args[1])
    n_outputs = shim.args[2]
    if len(shim.args) > 3:
        n_categories = np.asarray(shim.args[3])
    else:  # 1.9.1 trees are numeric-only: no categorical features
        n_categories = np.zeros(n_features, dtype=np.intp)
    tree = Tree(n_features, n_classes, n_outputs, n_categories)
    state = dict(shim.state)
    nodes = np.zeros(state["nodes"].shape, dtype=NODE_DTYPE)
    for field in state["nodes"].dtype.names:  # copy every old column by name
        nodes[field] = state["nodes"][field]
    state["nodes"] = nodes
    tree.__setstate__(state)
    return tree


_TREE_ESTIMATOR_NAMES = {
    "DecisionTreeClassifier", "DecisionTreeRegressor",
    "ExtraTreeClassifier", "ExtraTreeRegressor",
}


def _fix_old_trees(obj, seen=None):
    """Swap _OldTree placeholders in a loaded model for real 1.10 Trees.

    Walks containers and sklearn/src objects only; also gives old tree
    estimators the is_categorical_=None default 1.10 expects for
    numeric-only trees fitted before that attribute existed.
    """
    if seen is None:
        seen = set()
    if id(obj) in seen:
        return obj
    seen.add(id(obj))
    if isinstance(obj, _OldTree):
        return _adapt_old_tree(obj)
    if isinstance(obj, tuple):
        return tuple(_fix_old_trees(v, seen) for v in obj)
    if isinstance(obj, dict):
        for key in list(obj):
            obj[key] = _fix_old_trees(obj[key], seen)
        return obj
    if isinstance(obj, list):
        for i, value in enumerate(obj):
            obj[i] = _fix_old_trees(value, seen)
        return obj
    module = type(obj).__module__
    if (module.startswith("sklearn") or module.startswith("src")) and hasattr(obj, "__dict__"):
        for key, value in list(vars(obj).items()):
            setattr(obj, key, _fix_old_trees(value, seen))
        if type(obj).__name__ in _TREE_ESTIMATOR_NAMES and not hasattr(obj, "is_categorical_"):
            obj.is_categorical_ = None
    return obj


def _load_adapted(path: str):
    """joblib.load that also reads pre-1.10 sklearn trees (see _OldTree)."""
    import joblib.numpy_pickle as joblib_pickle

    original = joblib_pickle.NumpyUnpickler.find_class

    def find_class(self, module, name):
        if module == "sklearn.tree._tree" and name == "Tree":
            return _OldTree
        return original(self, module, name)

    joblib_pickle.NumpyUnpickler.find_class = find_class
    try:
        return _fix_old_trees(joblib.load(path))
    finally:
        joblib_pickle.NumpyUnpickler.find_class = original


def _load_with_regression_src(path: str):
    # Regression pickles reference src.* — point the top-level `src` package at
    # regression/ for this load (clustering uses the same name, handled there).
    for name in [m for m in list(sys.modules) if m == "src" or m.startswith("src.")]:
        del sys.modules[name]
    # Remove the other domain's root too: with both on sys.path, regression's
    # regular `src` package would shadow clustering's namespace `src`.
    sys.path = [p for p in sys.path if p not in (str(REGRESSION_DIR), str(CLUSTERING_DIR))]
    sys.path.insert(0, str(REGRESSION_DIR))
    return _load_adapted(path)


@st.cache_resource
def load_model(model_path: str):
    return _load_with_regression_src(model_path)


@st.cache_data
def sample_data() -> pd.DataFrame:
    df = pd.read_csv(REGRESSION_DIR / "data" / "H2.csv", low_memory=False)
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)
    return df


def _parse_settings(text) -> dict:
    if not isinstance(text, str) or not text.strip():
        return {"settings": "-" if text is None else str(text)}
    for parser in (ast.literal_eval, json.loads):
        try:
            parsed = parser(text)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {"settings": text}


def show_regression(model_name: str) -> None:
    prefix = REGRESSION_MODELS[model_name]
    results = pd.read_csv(REGRESSION_OUT / f"{prefix}_results.csv")
    comparison = pd.read_csv(REGRESSION_OUT / "comparison.csv")
    selected = comparison.loc[comparison["selected"] == True, "model"]  # noqa: E712
    selected_name = selected.iloc[0] if len(selected) else None

    st.title(model_name)
    if selected_name == prefix:
        st.success("Selected model: lowest cross-validated MAE in comparison.csv.")

    results_tab, curves_tab, tuning_tab, test_tab = st.tabs(
        ["Results", "Curves", "Tuning", "Test"]
    )

    with results_tab:
        table = results.set_index("version")
        st.subheader("Cross-validation (5-fold, training set)")
        st.dataframe(
            table[["cv_MAE", "cv_MAE_std", "cv_RMSE", "cv_R2", "seconds"]].round(3)
        )
        st.subheader("Test set")
        st.dataframe(table[["test_MAE", "test_RMSE", "test_R2"]].round(3))
        st.subheader("All tuned models (ranked by CV MAE)")
        overall = (
            comparison[comparison["version"] == "tuned"]
            .sort_values("cv_MAE")[["model", "cv_MAE", "test_MAE", "test_RMSE", "test_R2", "selected"]]
            .round(3)
        )
        st.dataframe(overall, hide_index=True)

    with curves_tab:
        left, right = st.columns(2)
        left.subheader("Baseline vs tuned (CV MAE)")
        left.image(str(REGRESSION_OUT / "baseline_vs_tuned.png"))
        right.subheader("Test-set predictions")
        if prefix == selected_name:
            right.image(str(REGRESSION_OUT / "selected_model_test.png"))
            right.caption("Selected model (tuned): predicted vs real, errors, residuals.")
        elif prefix == "random_forest":
            right.image(str(REGRESSION_OUT / "random_forest_test.png"))
        else:
            right.caption(
                "The test-set plot is saved only for the selected model"
                + (" and Random Forest." if prefix != "random_forest" else ".")
            )
        with st.expander("Feature importance (all models, baseline and tuned)"):
            st.image(str(REGRESSION_OUT / "feature_importance.png"))

    with tuning_tab:
        baseline_params = _parse_settings(results.loc[results["version"] == "baseline", "settings"].iloc[0])
        tuned_params = _parse_settings(results.loc[results["version"] == "tuned", "settings"].iloc[0])
        st.subheader("Best parameters")
        rows = [
            {
                "Parameter": name,
                "Baseline": str(baseline_params.get(name, "-")),
                "Tuned": str(tuned_params.get(name, baseline_params.get(name, "-"))),
            }
            for name in tuned_params
        ]
        rows += [
            {"Parameter": name, "Baseline": str(value), "Tuned": str(tuned_params.get(name, "-"))}
            for name, value in baseline_params.items()
            if name not in tuned_params
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True)

        st.subheader("Search results")
        search = pd.read_csv(REGRESSION_OUT / f"{prefix}_search.csv")
        if "rank" in search.columns:
            search = search.sort_values("rank")
        elif "cv_MAE" in search.columns:
            search = search.sort_values("cv_MAE")
        st.dataframe(search, hide_index=True)

        with st.expander("PCA experiment"):
            pca = pd.read_csv(REGRESSION_OUT / "pca_comparison.csv")
            st.dataframe(pca[pca["model"] == prefix], hide_index=True)
            st.image(str(REGRESSION_OUT / "pca_explained_variance.png"))
        with st.expander("Group check (similar bookings kept in the same fold)"):
            group = pd.read_csv(REGRESSION_OUT / "group_check.csv")
            st.dataframe(group[group["model"] == prefix], hide_index=True)

    with test_tab:
        _show_test(prefix)


def _show_test(prefix: str) -> None:
    st.subheader("Test a single booking (predict ADR)")
    files = {
        label: REGRESSION_ARTIFACTS / pattern.format(prefix=prefix)
        for label, pattern in VERSION_FILES.items()
    }
    files = {label: path for label, path in files.items() if path.exists()}
    if not files:
        st.info("No saved model (.joblib) is available for this model yet.")
        return

    version = st.selectbox(
        "Model configuration", list(files),
        index=list(files).index("tuned") if "tuned" in files else 0,
        key=f"reg_test_version_{prefix}",
    )
    try:
        model = load_model(str(files[version]))
    except Exception as exc:
        st.error(
            f"Could not load the saved model: {exc}. "
            "Install regression/requirements.txt (xgboost, optuna, torch) "
            "in the environment running this app."
        )
        return

    X = sample_data()
    keys = {f: f"reg_test_{prefix}_{version}_{f}" for f in RAW_INPUTS}

    def apply_sample(sample: dict) -> None:
        for f in RAW_INPUTS:
            if f not in sample:
                continue
            value = sample[f]
            if pd.isna(value):
                continue
            elif pd.api.types.is_integer_dtype(X[f]):
                value = int(value)
            elif pd.api.types.is_float_dtype(X[f]):
                value = float(value)
            else:
                value = str(value).strip()
            st.session_state[keys[f]] = value

    def set_random_sample() -> None:
        apply_sample(X.sample(1).iloc[0][RAW_INPUTS].to_dict())

    init_key = f"reg_test_initialized_{prefix}_{version}"
    if not st.session_state.get(init_key):
        set_random_sample()
        st.session_state[init_key] = True

    btn_random, btn_last = st.columns(2)
    if btn_random.button("Random realistic sample", key=f"reg_random_{prefix}_{version}"):
        set_random_sample()
    if btn_last.button(
        "Same sample as last run", key=f"reg_last_{prefix}_{version}",
        disabled="reg_last_sample" not in st.session_state,
    ):
        apply_sample(st.session_state["reg_last_sample"])

    cols = st.columns(3)
    for i, feature in enumerate(RAW_INPUTS):
        with cols[i % 3]:
            series = X[feature].dropna()
            if feature == "ArrivalDateMonth":
                st.selectbox(feature, MONTHS, key=keys[feature])
            elif pd.api.types.is_numeric_dtype(series) and series.nunique() > 2:
                if pd.api.types.is_integer_dtype(series):
                    st.number_input(
                        feature, min_value=int(series.min()),
                        max_value=int(series.max()), step=1, key=keys[feature],
                    )
                else:
                    st.number_input(
                        feature, min_value=float(series.min()),
                        max_value=float(series.max()), key=keys[feature],
                    )
            elif pd.api.types.is_numeric_dtype(series):
                st.selectbox(feature, options=[0, 1], key=keys[feature])
            else:
                options = sorted({str(v).strip() for v in series.unique()})
                st.selectbox(feature, options=options, key=keys[feature])

    if st.button("Predict ADR", key=f"reg_predict_{prefix}_{version}", type="primary"):
        sample = {f: st.session_state[keys[f]] for f in RAW_INPUTS}
        st.session_state["reg_last_sample"] = dict(sample)
        # Saved pipeline selects its 22 inputs itself (add_features + ColumnTransformer).
        raw = pd.DataFrame([sample])[RAW_INPUTS]
        try:
            predicted = float(model.predict(raw)[0])
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")
            return
        st.success(f"Predicted ADR: {predicted:.2f}")
        with st.expander("Entered sample"):
            st.dataframe(raw, hide_index=True)
