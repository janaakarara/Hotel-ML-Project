import importlib.util
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.ui_config import (  # noqa: E402
    CLUSTERING_ARTIFACTS,
    CLUSTERING_DIR,
    CLUSTERING_MODELS,
    CLUSTERING_MODELS_DIR,
    REGRESSION_DIR,
)

# Input columns of ClusteringPreprocessor (src/features/clustering_pipeline.py)
RAW_COLUMNS = [
    "Adults", "MarketSegment", "Meal", "Country", "CustomerType",
    "ReservedRoomType", "ArrivalDateMonth", "LeadTime", "StaysInWeekNights",
    "StaysInWeekendNights", "Children",
]
# Every raw H2 input except the IsCanceled target. Preprocessing in the
# pipeline order below drops outcome/future columns (stage 2), then the
# redundant columns (stage 3), keeping RAW_COLUMNS for the preprocessor.
ALL_INPUTS = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "Meal", "Country", "MarketSegment",
    "DistributionChannel", "IsRepeatedGuest", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "ReservedRoomType", "AssignedRoomType",
    "BookingChanges", "DepositType", "Agent", "Company", "DaysInWaitingList",
    "CustomerType", "ADR", "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
    "ReservationStatus", "ReservationStatusDate",
]
MODEL_FILES = {
    "kmeans": {"baseline": "kmeans_baseline_model.joblib", "tuned": "kmeans_tuned_model.joblib"},
    "gmm": {"baseline": "gmm_baseline_model.joblib", "tuned": "gmm_tuned_model.joblib"},
    "agglomerative": {
        "baseline": "agglomerative_baseline_model.joblib",
        "tuned": "agglomerative_tuned_model.joblib",
    },
    "dbscan": {"baseline": "dbscan_baseline_model.joblib", "tuned": "dbscan_tuned_model.joblib"},
}
SETTINGS = {
    "kmeans": {
        "baseline": "k=3, init=k-means++, n_init=10, max_iter=300",
        "tuned": "k=5, init=k-means++, n_init=10 (best of the k/init/n_init grid)",
    },
    "gmm": {
        "baseline": "n_components=3, covariance_type=full, reg_covar=1e-6, n_init=1",
        "tuned": "n_components=5, covariance_type=spherical, reg_covar=0.0001, n_init=20",
    },
    "agglomerative": {
        "baseline": "linkage=ward, metric=euclidean, k=4 (fitted on a 10,000-row sample; kNN assigns the rest)",
        "tuned": "linkage=average, metric=cosine, k=6 (10,000-row sample; distance-weighted kNN assigns the rest)",
    },
    "dbscan": {
        "baseline": "eps=0.5, min_samples=5 (sklearn defaults)",
        "tuned": "eps=2.0, min_samples=150",
    },
}
# PCA plot per variant, and the tuned model's extra plot
CURVES = {
    "kmeans": ("kmeans_baseline_pca2d.png", "pca.png", "k_curves.png"),
    "gmm": ("clustering_gmm_untuned_pca_2d.png", "clustering_gmm_tuned_pca_2d.png",
            "clustering_gmm_tuning_curves.png"),
    "agglomerative": ("pca.png", "pca.png", "dendrogram.png"),
    "dbscan": ("pca.png", "pca.png", "k_distance.png"),
}
# Tuning search table written by each tuned run.py
SEARCH_FILES = {
    "kmeans": "grid.csv",
    "gmm": "clustering_gmm_tuning_search.csv",
    "agglomerative": "tuning_grid.csv",
    "dbscan": "search_table.csv",
}


EXPERIMENTS_DIR = CLUSTERING_DIR / "experiments"
# Plots already placed elsewhere in the tabs, so "More plots" does not repeat them.
PROFILE_PNG = "cluster_profiles.png"
GMM_SOFT_DIR = CLUSTERING_MODELS_DIR / "gmm"


def _show_image(path: Path, caption: str | None = None) -> None:
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        st.caption(f"Missing plot: {path.name}")


def _pretty(name: str) -> str:
    stem = Path(name).stem
    for prefix in ("clustering_gmm_", "clustering_", "kmeans_baseline_"):
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break
    return stem.replace("_", " ").strip().capitalize()


@st.cache_resource
def _soft_module():
    spec = importlib.util.spec_from_file_location("gmm_soft_clustering", GMM_SOFT_DIR / "soft_clustering.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@st.cache_data
def _soft_posteriors() -> pd.DataFrame:
    return _soft_module().load_posteriors()


def _show_soft_clustering() -> None:
    st.subheader("Soft clustering: cluster densities on PC1 and posterior pies")
    posteriors_path = _outputs("gmm", "tuned") / "soft_clustering_posteriors.csv"
    if not posteriors_path.exists():
        _show_image(_outputs("gmm", "tuned") / "gmm_soft_clustering_pc1.png")
        return
    soft = _soft_module()
    df = _soft_posteriors()
    seed_key = "gmm_soft_seed"
    st.session_state.setdefault(seed_key, soft.SEED)
    if st.button("Draw 12 other real bookings", key="gmm_soft_redraw"):
        st.session_state[seed_key] = int(np.random.default_rng().integers(1, 1_000_000))
    picks = soft.pick_bookings(df, seed=st.session_state[seed_key])
    fig = soft.draw(df, picks, pc1_var_pct=soft.pc1_variance_pct())
    st.pyplot(fig)
    import matplotlib.pyplot as plt
    plt.close(fig)
    pcols = [c for c in df.columns if c[0] == "p" and c[1:].isdigit()]
    table = picks[["pc1"] + pcols].copy()
    table.columns = ["PC1"] + [f"C{c[1:]} {soft.NAMES.get(int(c[1:]), '')}" for c in pcols]
    with st.expander("Posterior probabilities of the 12 bookings shown"):
        st.dataframe(table.round(3), hide_index=True)
    st.caption(
        f"{soft.mixed_share(df):.0f}% of all bookings have a top posterior below "
        f"{soft.MIXED_BELOW:.0%} (mixed). A hard method like KMeans would show each circle as one colour."
    )


def _more_plots(algo: str) -> None:
    """Every other saved PNG of the algorithm (both variants) that no tab shows yet."""
    baseline_pca, tuned_pca, extra = CURVES[algo]
    shown = {
        ("baseline", baseline_pca), ("tuned", tuned_pca), ("tuned", extra),
        ("baseline", PROFILE_PNG), ("tuned", PROFILE_PNG),
        ("tuned", "gmm_soft_clustering_pc1.png"),
    }
    # Left over from an older run (raw-12D vs PCA-90, k=2); contradicts results.txt (k=6).
    if algo == "agglomerative":
        shown.add(("tuned", "tuning_curves.png"))
    for variant in ("baseline", "tuned"):
        files = sorted(
            p for p in _outputs(algo, variant).glob("*.png") if (variant, p.name) not in shown
        )
        if not files:
            continue
        st.subheader(f"More plots: {variant}")
        cols = st.columns(2)
        for i, path in enumerate(files):
            with cols[i % 2]:
                _show_image(path, _pretty(path.name))


def _load_with_clustering_src(path: str):
    # Clustering pickles reference src.* — point the top-level `src` package at
    # clustering/ for this load (regression uses the same name, handled there).
    for name in [m for m in list(sys.modules) if m == "src" or m.startswith("src.")]:
        del sys.modules[name]
    # Remove the other domain's root too: with both on sys.path, regression's
    # regular `src` package would shadow clustering's namespace `src`.
    sys.path = [p for p in sys.path if p not in (str(CLUSTERING_DIR), str(REGRESSION_DIR))]
    sys.path.insert(0, str(CLUSTERING_DIR))
    return joblib.load(path)


@st.cache_resource
def load_cluster_model(model_path: str):
    return _load_with_clustering_src(model_path)


@st.cache_resource
def load_preprocessor():
    return _load_with_clustering_src(str(CLUSTERING_ARTIFACTS / "clustering_preprocessor.joblib"))


@st.cache_data
def stage2_data() -> pd.DataFrame:
    return pd.read_csv(CLUSTERING_DIR / "data" / "processed" / "h2_clustering_stage2.csv")


@st.cache_data
def stage5_matrix() -> np.ndarray:
    # The 12-D frequency matrix the DBSCAN models were fitted on (row order matches labels)
    return pd.read_csv(
        CLUSTERING_DIR / "data" / "processed" / "h2_clustering_stage5_frequency.csv"
    ).to_numpy(dtype=float)


@st.cache_resource
def dbscan_core(model_path: str):
    """DBSCAN has no predict(); assign by the nearest core sample within eps."""
    model = load_cluster_model(model_path)
    X = stage5_matrix()
    core_idx = model.core_sample_indices_
    neighbours = NearestNeighbors(n_neighbors=1).fit(X[core_idx])
    return neighbours, model.labels_[core_idx], float(model.eps)


def _outputs(algo: str, variant: str) -> Path:
    return CLUSTERING_MODELS_DIR / algo / variant / "outputs"


def _cluster_descriptions(algo: str, variant: str) -> str:
    path = _outputs(algo, variant) / "results.txt"
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8")
    marker = "=== CLUSTER DESCRIPTIONS ==="
    return text.split(marker, 1)[1].strip() if marker in text else ""


def show_clustering(model_name: str) -> None:
    algo = CLUSTERING_MODELS[model_name]
    st.title(model_name)

    results_tab, curves_tab, tuning_tab, profiles_tab, experiments_tab, test_tab = st.tabs(
        ["Results", "Curves", "Tuning", "Profiles", "Experiments", "Test"]
    )

    with results_tab:
        st.subheader("All models on one common ruler (comparison.csv)")
        comparison = pd.read_csv(CLUSTERING_MODELS_DIR / "comparison.csv")
        table = comparison[comparison["model"] == algo].set_index("variant")
        cols = ["clusters", "noise_pct", "silhouette_common", "davies_bouldin", "calinski_harabasz"]
        st.dataframe(table[cols].round(4))
        st.caption(
            "Silhouette is computed on the same fixed 10,000-row sample in the "
            "12-D frequency space for every model/variant (noise counts as its own group)."
        )
        st.subheader("All models, all metrics")
        _show_image(CLUSTERING_MODELS_DIR / "comparison_all_metrics.png")

    with curves_tab:
        baseline_pca, tuned_pca, extra = CURVES[algo]
        left, right = st.columns(2)
        left.subheader("Baseline clusters (PCA view)")
        left.image(str(_outputs(algo, "baseline") / baseline_pca))
        right.subheader("Tuned clusters (PCA view)")
        right.image(str(_outputs(algo, "tuned") / tuned_pca))
        st.subheader("How the tuned model was chosen")
        st.image(str(_outputs(algo, "tuned") / extra))
        if algo == "gmm":
            _show_soft_clustering()
        _more_plots(algo)

    with tuning_tab:
        st.subheader("Settings")
        st.dataframe(
            pd.DataFrame(
                [{"Variant": v, "Settings": s} for v, s in SETTINGS[algo].items()]
            ),
            hide_index=True,
        )
        st.subheader("Tuned search results")
        search = pd.read_csv(_outputs(algo, "tuned") / SEARCH_FILES[algo])
        for col in ("silhouette", "sil"):
            if col in search.columns:
                search = search.sort_values(col, ascending=False)
                break
        st.dataframe(search, hide_index=True)

    with profiles_tab:
        variant = st.radio(
            "Variant", ["baseline", "tuned"], horizontal=True,
            key=f"clus_profile_variant_{algo}",
        )
        _show_image(_outputs(algo, variant) / PROFILE_PNG, "Cluster profiles (ADR and cancellation are shown only to describe the clusters)")
        profiles = pd.read_csv(_outputs(algo, variant) / "cluster_profiles.csv")
        if algo == "dbscan" and variant == "baseline":
            st.warning(
                f"The baseline DBSCAN found {len(profiles) - 1:,} clusters (+ noise), "
                "so this table is not a usable segmentation."
            )
        st.dataframe(profiles, hide_index=True)
        descriptions = _cluster_descriptions(algo, variant)
        if descriptions:
            with st.expander("Cluster descriptions"):
                st.text(descriptions)

    with experiments_tab:
        _show_experiments()

    with test_tab:
        _show_test(algo)


def _show_experiments() -> None:
    st.caption("Experiments that compare encodings, settings and ideas across all models (not specific to this one).")
    compare = EXPERIMENTS_DIR / "comparing_experiments" / "outputs"
    st.subheader("Encoding comparison across all models")
    _show_image(compare / "all_models_encoding_comparison.png")
    winners = compare / "all_models_winners.txt"
    if winners.exists():
        with st.expander("Winners per model"):
            st.text(winners.read_text(encoding="utf-8"))
    st.subheader("Grid search")
    for name, title in (
        ("grid_final_comparison.png", "Final comparison"),
        ("grid_heatmaps.png", "Heatmaps"),
        ("grid_k_curves.png", "k curves"),
    ):
        _show_image(compare / "grid" / name, title)
    grid_winners = compare / "grid" / "grid_winners.txt"
    if grid_winners.exists():
        with st.expander("Grid winners"):
            st.text(grid_winners.read_text(encoding="utf-8"))
    with st.expander("Rejected ideas (tested, not adopted)"):
        rejected = EXPERIMENTS_DIR / "rejected_ideas"
        for folder, name, title in (
            ("fix_test_outputs", "fix_test_chart.png", "Fix test"),
            ("improve_test_outputs", "improve_test_chart.png", "Improve test"),
            ("improve_test_outputs", "profile_heatmap.png", "Profile heatmap"),
        ):
            _show_image(rejected / folder / name, title)
        for folder, name in (
            ("fix_test_outputs", "fix_test_summary.txt"),
            ("improve_test_outputs", "improve_test_summary.txt"),
        ):
            summary = rejected / folder / name
            if summary.exists():
                st.text(summary.read_text(encoding="utf-8"))


@st.cache_data
def raw_h2_data() -> pd.DataFrame:
    return pd.read_csv(CLUSTERING_DIR / "data" / "raw" / "H2.csv", low_memory=False)


def _predict_cluster(algo: str, model, model_path: Path, features: pd.DataFrame) -> int:
    values = features.to_numpy(dtype=float)
    if isinstance(model, dict):  # Agglomerative: kNN fitted on the sample assigns new rows
        return int(model["knn"].predict(values)[0])
    if algo == "dbscan":
        neighbours, core_labels, eps = dbscan_core(str(model_path))
        distance, idx = neighbours.kneighbors(values)
        return int(core_labels[idx[0, 0]]) if distance[0, 0] <= eps else -1
    return int(model.predict(values)[0])


def _show_test(algo: str) -> None:
    st.subheader("Test a single booking (assign a cluster)")
    files = {
        label: CLUSTERING_ARTIFACTS / name for label, name in MODEL_FILES[algo].items()
    }
    files = {label: path for label, path in files.items() if path.exists()}
    if not files:
        st.info("No saved model (.joblib) is available for this model yet.")
        return

    variant = st.selectbox(
        "Model configuration", list(files),
        index=list(files).index("tuned") if "tuned" in files else 0,
        key=f"clus_test_variant_{algo}",
    )
    try:
        preprocessor = load_preprocessor()
        model = load_cluster_model(str(files[variant]))
    except Exception as exc:
        st.error(f"Could not load the saved model: {exc}")
        return

    X = raw_h2_data()
    keys = {f: f"clus_test_{algo}_{variant}_{f}" for f in ALL_INPUTS}

    def apply_sample(sample: dict) -> None:
        for f in ALL_INPUTS:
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
        apply_sample(X.sample(1).iloc[0][ALL_INPUTS].to_dict())

    init_key = f"clus_test_initialized_{algo}_{variant}"
    if not st.session_state.get(init_key):
        set_random_sample()
        st.session_state[init_key] = True

    btn_random, btn_last = st.columns(2)
    if btn_random.button("Random realistic sample", key=f"clus_random_{algo}_{variant}"):
        set_random_sample()
    if btn_last.button(
        "Same sample as last run", key=f"clus_last_{algo}_{variant}",
        disabled="clus_last_sample" not in st.session_state,
    ):
        apply_sample(st.session_state["clus_last_sample"])

    cols = st.columns(3)
    for i, feature in enumerate(ALL_INPUTS):
        with cols[i % 3]:
            series = X[feature].dropna()
            if feature == "ArrivalDateMonth":
                st.selectbox(feature, list(range(1, 13)), key=keys[feature])
            elif pd.api.types.is_numeric_dtype(series):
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
            else:
                options = sorted({str(v).strip() for v in series.unique()})
                st.selectbox(feature, options=options, key=keys[feature])

    if st.button("Assign cluster", key=f"clus_predict_{algo}_{variant}", type="primary"):
        sample = {f: st.session_state[keys[f]] for f in ALL_INPUTS}
        st.session_state["clus_last_sample"] = dict(sample)
        # Raw booking -> stage 2 (drop outcome/future) -> stage 3 (drop redundant)
        # -> RAW_COLUMNS for the ClusteringPreprocessor (transforms + scales).
        raw = pd.DataFrame([sample])[ALL_INPUTS][RAW_COLUMNS]
        try:
            features = preprocessor.transform(raw)
            cluster = _predict_cluster(algo, model, files[variant], features)
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")
            return
        label = "noise (not assigned to any cluster)" if cluster == -1 else f"C{cluster}"
        st.success(f"Cluster: {label}")
        profiles = pd.read_csv(_outputs(algo, variant) / "cluster_profiles.csv")
        row = profiles[profiles["cluster"] == cluster]
        if not row.empty:
            with st.expander("This cluster's profile"):
                st.dataframe(
                    pd.DataFrame(
                        {"Field": row.columns, "Value": row.iloc[0].astype(str).values}
                    ),
                    hide_index=True,
                )
        with st.expander("Entered sample"):
            st.dataframe(raw, hide_index=True)
