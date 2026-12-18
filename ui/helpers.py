import joblib
import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
CLASSIFICATION_ROOT = ROOT / "classification"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# classification's pipeline/config modules are imported as top-level packages
if str(CLASSIFICATION_ROOT) not in sys.path:
    sys.path.insert(0, str(CLASSIFICATION_ROOT))

from pipeline.data import load_data
from ui.inference import predict_uploaded_data
from ui.ui_config import METRICS, MODEL_FILES, PARAM_NAMES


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
    # ensemble_best_params.json holds flat best_params (kind/weights) + thresholds
    config = json.loads((folder / f"{prefix}_best_params.json").read_text())
    params = config["best_params"]

    st.subheader("Decision thresholds")
    for label, key in (
        ("Baseline threshold", "baseline_threshold"),
        ("Tuned threshold", "decision_threshold"),
    ):
        if key in config:
            st.write(f"{label}: {float(config[key]):.4f} ({config.get('threshold_mode', '-')})")

    st.subheader("Ensemble setup")
    st.write(f"Type: {params['kind']}, weights: {params['weights']}")
    st.caption("Members: tuned Random Forest + tuned HistGradientBoosting (see ensemble.py).")

    if (folder / "ensemble_voting_grid_search_results.csv").exists():
        with st.expander("Voting grid search"):
            st.dataframe(
                pd.read_csv(folder / "ensemble_voting_grid_search_results.csv"),
                hide_index=True,
            )
    if (folder / "ensemble_stacking_grid_search_results.csv").exists():
        with st.expander("Stacking grid search"):
            st.dataframe(
                pd.read_csv(folder / "ensemble_stacking_grid_search_results.csv"),
                hide_index=True,
            )
def show_tuning(folder: Path, prefix: str, results: pd.DataFrame) -> None:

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


@st.cache_resource
def load_model(model_path: str):
    return joblib.load(model_path)


@st.cache_data
def raw_features() -> pd.DataFrame:
    # Raw H2 rows (all 31 columns, incl. target), stripped like load_data() does.
    # The Test form asks for every raw input; preprocessing drops/excludes
    # during prediction (no need to pre-clean the sample here).
    from classification.config import DATA_FILE

    df = pd.read_csv(str(DATA_FILE))
    for col in df.select_dtypes(exclude="number").columns:
        df[col] = df[col].astype(str).str.strip()
    return df


@st.cache_data
def training_features() -> pd.DataFrame:
    # classification reads its data via a path relative to classification/
    cwd = os.getcwd()
    os.chdir(CLASSIFICATION_ROOT)
    try:
        X, _ = load_data()
    finally:
        os.chdir(cwd)
    return X


def raw_training_features() -> pd.DataFrame:
    # Raw booking rows for the Test form's widget ranges/option lists.
    # Classification preprocessing drops/excludes during prediction, so the
    # form samples from raw H2 (all 31 columns) rather than cleaned features.
    return raw_features()


def saved_threshold(folder: Path, prefix: str, config: str) -> float:
    """Decision threshold recorded by training for this model/config."""
    payload = json.loads((folder / f"{prefix}_best_params.json").read_text())
    key = "decision_threshold" if config == "tuned" else "baseline_threshold"
    return float(payload[key])


def show_test(folder: Path, prefix: str, model_name: str) -> None:
    st.subheader("Test a single booking")
    files = MODEL_FILES.get(model_name) or {}
    if not files:
        st.info("No saved model (.joblib) is available for this model yet, "
                "so predictions are not available.")
        return

    config = st.selectbox(
        "Model configuration", list(files),
        index=list(files).index("tuned") if "tuned" in files else 0,
        key=f"test_config_{model_name}",
    )
    model_path = folder / files[config]
    if not model_path.exists():
        st.error(f"Saved model not found: {model_path.name}")
        return
    try:
        loaded = load_model(str(model_path))
    except Exception as exc:  # e.g. torch missing for KNN
        st.error(f"Could not load the saved model: {exc}")
        return
    if hasattr(loaded, "best_threshold_"):  # TunedThresholdClassifierCV wrapper
        pipeline = loaded.estimator_
        threshold = float(loaded.best_threshold_)
    else:
        pipeline = loaded
        try:
            threshold = saved_threshold(folder, prefix, config)
        except Exception:  # older artifacts without recorded thresholds
            threshold = 0.5

    features = list(pipeline.feature_names_in_)
    X = raw_training_features()
    # Ask for every raw input (all 30 columns except the target). Preprocessing
    # drops config.DROPPED_COLUMNS before predict.
    raw_input_features = [c for c in X.columns if c != "IsCanceled"]
    keys = {f: f"test_{model_name}_{config}_{f}" for f in raw_input_features}

    def apply_sample(sample: dict) -> None:
        for f in raw_input_features:
            if f not in sample:
                continue
            value = sample[f]
            if pd.isna(value):
                continue
            if pd.api.types.is_integer_dtype(X[f]):
                value = int(value)
            elif pd.api.types.is_float_dtype(X[f]):
                value = float(value)
            else:
                value = str(value).strip()
            st.session_state[keys[f]] = value

    def set_random_sample() -> None:
        # A randomly chosen real booking: every value is observed, so the
        # combination stays realistic (feature correlations preserved).
        apply_sample(X.sample(1).iloc[0][raw_input_features].to_dict())

    init_key = f"test_initialized_{model_name}_{config}"
    if not st.session_state.get(init_key):
        set_random_sample()
        st.session_state[init_key] = True
    btn_random, btn_last = st.columns(2)
    if btn_random.button("Random realistic sample", key=f"test_random_{model_name}_{config}"):
        set_random_sample()
    if btn_last.button("Same sample as last run", key=f"test_last_{model_name}_{config}",
                       disabled="test_last_sample" not in st.session_state):
        apply_sample(st.session_state["test_last_sample"])

    cols = st.columns(3)
    for i, feature in enumerate(raw_input_features):
        with cols[i % 3]:
            series = X[feature].dropna()
            if pd.api.types.is_numeric_dtype(series) and series.nunique() > 2:
                if pd.api.types.is_integer_dtype(series):
                    st.number_input(feature, min_value=int(series.min()),
                                    max_value=int(series.max()), step=1, key=keys[feature])
                else:
                    st.number_input(feature, min_value=float(series.min()),
                                    max_value=float(series.max()), key=keys[feature])
            elif pd.api.types.is_numeric_dtype(series):
                st.selectbox(feature, options=[0, 1], key=keys[feature])
            else:
                st.selectbox(feature, options=sorted(series.unique().tolist()),
                             key=keys[feature])

    if st.button("Predict", key=f"test_predict_{model_name}_{config}", type="primary"):
        sample = {f: st.session_state[keys[f]] for f in raw_input_features}
        st.session_state["test_last_sample"] = dict(sample)
        raw = pd.DataFrame([sample])[raw_input_features]
        try:
            predictions = predict_uploaded_data(raw, pipeline, threshold)
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")
            return
        prob = float(predictions.iloc[0]["Cancellation probability"])
        st.success(f"Prediction: {predictions.iloc[0]['Prediction']} "
                   f"(probability {prob:.1%}, threshold {threshold:.3f})")
        st.progress(prob)
        with st.expander("Entered sample"):
            st.dataframe(raw, hide_index=True)


