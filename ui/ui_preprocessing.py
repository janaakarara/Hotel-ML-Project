import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.ui_config import (  # noqa: E402
    CLASSIFICATION_ROOT,
    CLUSTERING_DIR,
    REGRESSION_OUT,
)

# classification's pipeline modules are imported as top-level packages (see helpers.py)
if str(CLASSIFICATION_ROOT) not in sys.path:
    sys.path.insert(0, str(CLASSIFICATION_ROOT))

from classification.pipeline.preprocess import preprocess  # noqa: E402

CLASSIFICATION_CSV = CLASSIFICATION_ROOT / "artifacts" / "csv"
CLASSIFICATION_PNG = CLASSIFICATION_ROOT / "artifacts" / "png"
CLUSTERING_OUT = CLUSTERING_DIR / "outputs"
CLUSTERING_PROCESSED = CLUSTERING_DIR / "data" / "processed"


def _images(paths) -> None:
    paths = [p for p in paths if Path(p).exists()]
    for i in range(0, len(paths), 2):
        cols = st.columns(2)
        for col, path in zip(cols, paths[i : i + 2]):
            col.image(str(path))


def _table(path, caption: str | None = None) -> None:
    if caption:
        st.caption(caption)
    if Path(path).exists():
        st.dataframe(pd.read_csv(path), hide_index=True)
    else:
        st.info(f"Missing file: {Path(path).name}")


def _json_table(path) -> None:
    if not Path(path).exists():
        return
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if all(isinstance(v, dict) for v in data.values()):
        table = pd.DataFrame.from_dict(data, orient="index").reset_index(names="Parameter")
    else:
        table = pd.DataFrame(
            [{"Parameter": k, "Value": str(v)} for k, v in data.items()]
        )
    st.dataframe(table, hide_index=True)


def _after(text: str) -> None:
    st.info(f"**After this step:** {text}")


@st.cache_data
def _classification_stats():
    raw = pd.read_csv(CLASSIFICATION_ROOT / "data" / "H2.csv")
    _, detail = preprocess(raw)
    dropped = detail["dropped_columns"]
    summary = pd.DataFrame(
        [
            ("Input rows × columns", f"{detail['input']['rows']:,} × {detail['input']['columns']}"),
            (
                f"After dropping {len(dropped)} columns",
                f"{detail['input']['rows']:,} × {detail['input']['columns'] - len(dropped)}",
            ),
            (
                "Undefined DistributionChannel rows removed",
                f"{detail['undefined_distribution_channel_rows_removed']:,}",
            ),
            ("Output rows × columns", f"{detail['output']['rows']:,} × {detail['output']['columns']}"),
        ],
        columns=["Step", "Result"],
    )
    return summary


def _classification() -> None:
    rates_tab, experiments_tab, pipeline_tab = st.tabs(
        [
            "1 · Cancellation rates",
            "2 · RF experiments",
            "3 · Pipeline steps",
        ]
    )

    with pipeline_tab:
        st.caption(
            "Final pipeline (classification/config.py DROPPED_COLUMNS + "
            "classification/pipeline/preprocess.py): drop the 7 leakage/future columns "
            "(ReservationStatus, ReservationStatusDate, RequiredCarParkingSpaces, "
            "AssignedRoomType, BookingChanges, DaysInWaitingList, "
            "TotalOfSpecialRequests), then drop DistributionChannel = Undefined rows. "
            "Agent/Company are treated as categories. There is no binarization step — "
            "BookingChanges is dropped outright (the binarized version in tab 1 was an "
            "earlier experiment, shown for history only)."
        )
        summary = _classification_stats()
        st.dataframe(summary, hide_index=True)
        _after(
            "53,239 × 31 → 53,235 × 24. The 7 leakage/future columns above are gone, "
            "only 4 Undefined-channel rows were removed, and nothing is binarized. "
            "Everything downstream (the stratified split and every model) works on "
            "this 24-column table, which still includes the IsCanceled target."
        )

    with rates_tab:
        st.caption(
            "All cancellation-rate checks in one place: by previous cancellations, ADR band, "
            "agent, country, distribution channel, booking changes, meal, parking spaces, "
            "market segment, assigned room type and company."
        )
        _images(
            [
                CLASSIFICATION_PNG / "previous_cancellations_vs_is_canceled.png",
                CLASSIFICATION_PNG / "adr_cancellation_rate_chart.png",
                CLASSIFICATION_PNG / "agent_cancellation_rates.png",
                CLASSIFICATION_PNG / "country_cancellation_rates.png",
            ]
        )
        _table(CLASSIFICATION_CSV / "adr_cancellation_summary.csv", "Cancellation rate by ADR band")
        _table(
            CLASSIFICATION_CSV / "cancellation_by_distribution_channel.csv",
            "Cancellation rate by DistributionChannel — the Undefined group is removed by the pipeline.",
        )
        left, right = st.columns(2)
        with left:
            _table(CLASSIFICATION_CSV / "cancellation_by_booking_changes.csv", "Original BookingChanges (exploration — column dropped by the final pipeline)")
        with right:
            _table(CLASSIFICATION_CSV / "cancellation_by_booking_changes_binary.csv", "Binarized BookingChanges (earlier experiment — not used by the final pipeline)")
        with st.expander("Other cancellation-rate tables"):
            _table(CLASSIFICATION_CSV / "cancellation_by_meal.csv", "By meal")
            _table(CLASSIFICATION_CSV / "cancellation_by_parking_spaces.csv", "By required parking spaces")
            _table(CLASSIFICATION_CSV / "cancellation_by_segment.csv", "By market segment")
            _table(CLASSIFICATION_CSV / "cancellation_by_assigned_room_type.csv", "By assigned room type")
            _table(CLASSIFICATION_CSV / "canellation_by_company.csv", "By company (booking has a company or not)")
        _after(
            "Exploration only — the dataset does not change here"
        )

    with experiments_tab:
        st.caption(
            "Original features vs dropping ReservationStatusDate vs binarizing previous bookings."
        )
        _images(
            [
                CLASSIFICATION_PNG / "random_forest_feature_importance.png",
                CLASSIFICATION_PNG / "random_forest_feature_importance_without_status_date.png",
                CLASSIFICATION_PNG / "random_forest_feature_importance_binary_previous_bookings.png",
            ]
        )
        _after(
            "Historical experiment, on the feature set used at the time: dropping "
            "ReservationStatusDate removes the top feature (importance 0.207 — leakage) "
            "and takes that RF feature set from 29 → 28; binarizing previous bookings instead "
            "leaves importances virtually unchanged (top: Country, DepositType, LeadTime). "
            "The final pipeline (tab 3) drops ReservationStatus and ReservationStatusDate as "
            "part of its 7 leakage/future columns, and drops BookingChanges outright rather "
            "than binarizing it."
        )


REGRESSION_STEPS = pd.DataFrame(
    [
        ("1 · Read & tidy", "Strip text padding; Country CN → CHN; verify 79,330 × 31 shape."),
        ("2 · Clean (load)", "Drop exact duplicates, 0 guests, >2 babies, ADR > 1000, stays > 24 nights."),
        ("3 · Split", "80/20 stratified by IsCanceled (seed 42); free stays (ADR = 0) excluded."),
        (
            "4 · Feature engineering",
            "13 extra features: LogLeadTime, TotalNights, WeekendShare, TotalGuests, "
            "HasChildren, HasCompany, month/dow/week sin+cos, TimeIndex.",
        ),
        (
            "5 · Preprocessing pipeline",
            "Numeric: median impute + scale. Categorical: 'Unknown' fill + one-hot; "
            "categories under 0.1% of training rows share one infrequent column.",
        ),
        (
            "Excluded (leakage)",
            "ReservationStatus/Date, IsCanceled, AssignedRoomType, BookingChanges, "
            "DaysInWaitingList, RequiredCarParkingSpaces, TotalOfSpecialRequests.",
        ),
    ],
    columns=["Step", "What happens"],
)


def _regression() -> None:
    clean_tab, features_tab, graphs_tab, summary_tab = st.tabs(
        ["1 · Clean & split", "2 · Features & pipeline", "3 · EDA graphs", "4 · Data summary"]
    )

    with clean_tab:
        st.dataframe(REGRESSION_STEPS.iloc[:3], hide_index=True)
        st.caption("Data quality (before → after cleaning)")
        quality = pd.read_csv(
            REGRESSION_OUT / "eda_quality.csv", header=None, names=["Check", "Value"]
        )
        st.dataframe(quality, hide_index=True)
        _after(
            "79,330 × 31 raw → 53,239 cleaned rows → train 41,833 / test 10,454 "
            "(ADR = 0 free stays excluded from both). Every regression model uses this same "
            "split (seed 42, stratified by IsCanceled); the test set is only scored once per model."
        )

    with features_tab:
        st.dataframe(REGRESSION_STEPS.iloc[3:], hide_index=True)
        _table(
            REGRESSION_OUT / "eda_leakage.csv",
            "Leakage evidence: mean ADR when a later-known fact is true vs false — why those columns are excluded.",
        )
        _after(
            "The 22 booking-time inputs become 159 prepared columns (12 numeric + 13 engineered "
            "= 25 scaled numbers; 9 categoricals one-hot encoded, rare categories under 0.1% "
            "merged into one infrequent column). Models only ever see booking-time inputs."
        )

    with graphs_tab:
        _images(
            [
                REGRESSION_OUT / "eda_histograms.png",
                REGRESSION_OUT / "eda_adr.png",
            ]
        )
        _after(
            "Exploration only — no rows or columns change. The histograms expose the skew and "
            "outliers behind the cleaning thresholds (and the log(1 + ADR) target used by the "
            "linear model); the ADR-by-month/room-type plots show the price structure the "
            "feature engineering in tab 2 encodes."
        )

    with summary_tab:
        _table(REGRESSION_OUT / "eda_summary.csv", "Column summary of the raw file")
        _after(
            "Exploration only — the dataset does not change here. Types, missing counts and skew "
            "per column are what justify the pipeline in tab 2: median imputation + scaling for "
            "numbers, 'Unknown' fill + one-hot encoding for text."
        )


CLUSTERING_DROPPED = pd.DataFrame(
    [
        ("IsCanceled", "outcome", "The classification target."),
        ("ReservationStatus", "outcome", "Final status: a copy of IsCanceled."),
        ("ReservationStatusDate", "outcome", "Date the final status was set."),
        ("AssignedRoomType", "future event", "Assigned near check-in."),
        ("BookingChanges", "future event", "Changes counted until check-in/cancellation."),
        ("DepositType", "future event", "Payments before arrival/cancellation."),
        ("RequiredCarParkingSpaces", "suspected future", "0 of 1,886 bookings with parking canceled."),
        ("TotalOfSpecialRequests", "suspected future", "Timing unclear."),
        ("ADR", "outcome-like", "Regression target; used only to describe clusters."),
    ],
    columns=["Column", "Type", "Reason"],
)


def _clustering() -> None:
    cleaning_tab, drop_tab, redundancy_tab, skew_tab, scaling_tab, encoding_tab = st.tabs(
        [
            "1 · Cleaning",
            "2 · Drop outcome/future",
            "3 · Redundancy",
            "4 · Skew & categories",
            "5 · Scaling",
            "6 · Encoding",
        ]
    )

    with cleaning_tab:
        _table(CLUSTERING_PROCESSED / "cleaning_log.csv", "Every removal rule and its row count: 79,330 → 53,036 rows")
        _table(CLUSTERING_PROCESSED / "column_summary.csv")
        _after(
            "79,330 × 31 → 53,036 rows: 25,902 exact duplicates removed first, then 0-guest, "
            "0-night, Babies > 2, ADR > 1000 and Undefined-segment/channel rows. Text is stripped, "
            "'NULL'/empty become missing (then handled per column), and ArrivalDateMonth becomes "
            "1–12. Output: h2_clean.csv, which feeds stage 2."
        )

    with drop_tab:
        st.caption("Kept afterwards only to describe clusters (profile columns), never to cluster.")
        st.dataframe(CLUSTERING_DROPPED, hide_index=True)
        _after(
            "53,036 → 52,817 rows (219 zero-adult bookings removed) and 31 → 22 columns. "
            "The 9 dropped outcome/future columns are saved separately (profile columns, same "
            "row order) and used only afterwards to describe the clusters."
        )

    with redundancy_tab:
        _images(
            [
                CLUSTERING_OUT / "02_redundancy" / "stage2a_constancy.png",
                CLUSTERING_OUT / "02_redundancy" / "stage2a_spearman.png",
                CLUSTERING_OUT / "02_redundancy" / "stage2a_cramers_v.png",
                CLUSTERING_OUT / "02_redundancy" / "stage2a_eta.png",
            ]
        )
        _table(CLUSTERING_OUT / "02_redundancy" / "stage2a_flagged_pairs.csv", "Flagged redundant pairs")
        _after(
            "Rows unchanged (52,817); 22 → 11 columns. Dropped: 5 near-constant columns "
            "(>97% zeros: Babies, DaysInWaitingList, PreviousCancellations, "
            "PreviousBookingsNotCanceled, IsRepeatedGuest), the redundant DistributionChannel / "
            "Agent / has_company / ArrivalDateWeekNumber, plus ArrivalDateDayOfMonth and "
            "ArrivalDateYear by judgment. Output stage2.csv holds the 11 source columns all "
            "later stages use."
        )

    with skew_tab:
        _images(
            [
                CLUSTERING_OUT / "03_skew_and_categories" / "stage3a_numeric_skew.png",
                CLUSTERING_OUT / "03_skew_and_categories" / "stage3a_categorical_shares.png",
                CLUSTERING_OUT / "03_skew_and_categories" / "stage3c_categories_after_grouping.png",
                CLUSTERING_OUT / "03_skew_and_categories" / "stage3c_country_group_profile.png",
            ]
        )
        _table(CLUSTERING_OUT / "03_skew_and_categories" / "stage3a_numeric_skew.csv", "Best transform per numeric column")
        _table(CLUSTERING_OUT / "03_skew_and_categories" / "stage3a_rare_categories.csv", "Rare categories to merge")
        _table(CLUSTERING_OUT / "03_skew_and_categories" / "stage3c_category_shares.csv", "Category shares after grouping")
        _json_table(CLUSTERING_PROCESSED / "stage3_transform_params.json")
        _after(
            "Shape unchanged (52,817 × 11); values change: LeadTime and StaysInWeekNights get a "
            "Yeo–Johnson transform (λ ≈ 0.25 / 0.18), StaysInWeekendNights is square-rooted, "
            "Children becomes HasChildren (0/1), Country is grouped into 4 groups, and rare "
            "Meal / CustomerType / MarketSegment / ReservedRoomType values are merged. "
            "No rows or columns are added or removed."
        )

    with scaling_tab:
        _images(
            [
                CLUSTERING_OUT / "04_scaling" / "stage4a_scaling_distributions.png",
                CLUSTERING_OUT / "04_scaling" / "stage4a_scaling_spread.png",
            ]
        )
        _table(CLUSTERING_OUT / "04_scaling" / "stage4a_scaling_ranking.csv", "Which scaler wins per column")
        _table(CLUSTERING_OUT / "04_scaling" / "stage4a_scaling_summary.csv")
        _json_table(CLUSTERING_PROCESSED / "stage4_scaler_params.json")
        _after(
            "Same shape (52,817 × 11); the 5 numeric outputs (Adults, LeadTime_yj, "
            "StaysInWeekNights_yj, StaysInWeekendNights_sqrt, HasChildren) are standardized to "
            "mean 0 / std 1 using the training mean/std saved in stage4_scaler_params.json. "
            "Categoricals and month are untouched at this stage."
        )

    with encoding_tab:
        _images(
            [
                CLUSTERING_OUT / "05_encoding_balance" / "stage5a_balance_current.png",
                CLUSTERING_OUT / "05_encoding_balance" / "stage5a_balance_frequency.png",
            ]
        )
        _table(CLUSTERING_OUT / "05_encoding_balance" / "stage5a_balance_current.csv", "Balance: one-hot version")
        _table(CLUSTERING_OUT / "05_encoding_balance" / "stage5a_balance_frequency.csv", "Balance: frequency version (the one used)")
        st.caption(
            "Final features fed to the models (frequency encoding, 12 columns): Adults, "
            "MarketSegment, Meal, Country, CustomerType, ReservedRoomType, LeadTime_yj, "
            "StaysInWeekNights_yj, StaysInWeekendNights_sqrt, HasChildren, "
            "ArrivalMonth_sin, ArrivalMonth_cos."
        )
        with st.expander("Frequency-encoding parameters"):
            _json_table(CLUSTERING_PROCESSED / "stage5_frequency_maps.json")
        _after(
            "52,817 × 11 → 52,817 × 12, the final matrix: the 5 categoricals are "
            "frequency-encoded and z-scored (chosen over the saved 29-column one-hot version) "
            "and month becomes sin/cos. This exact 12-column matrix is the input every "
            "clustering model — and the UI Test preprocessor — uses."
        )


PAGES = {
    "Classification": _classification,
    "Clustering": _clustering,
    "Regression": _regression,
}


def show_preprocessing(task_name: str) -> None:
    st.title(f"{task_name} — Preprocessing")
    PAGES[task_name]()
