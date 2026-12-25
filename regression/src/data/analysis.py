"""Data analysis (EDA): data quality, summary statistics, leakage evidence and plots."""
import calendar

import matplotlib.pyplot as plt
import pandas as pd

from src.config import OUT, save
from src.data.dataset import load, read, tidy


def analyze():
    """Tables and figures in outputs/."""
    OUT.mkdir(exist_ok=True)
    raw, df = read(), load()
    quality = pd.Series({
        "rows x columns": f"{raw.shape[0]} x {raw.shape[1]}",
        "exact duplicate rows": raw.duplicated().sum(),
        "bookings with 0 guests": (raw.Adults + raw.Children.fillna(0) + raw.Babies == 0).sum(),
        "bookings with more than 2 babies": (raw.Babies > 2).sum(),
        "ADR above 1000": (raw.ADR > 1000).sum(),
        "stays longer than 24 nights": (raw.StaysInWeekendNights + raw.StaysInWeekNights > 24).sum(),
        "rows left after cleaning": len(df),
        "free stays (ADR 0) in them, not used by the models": (df.ADR == 0).sum(),
    })
    summary = pd.DataFrame({"type": raw.dtypes.astype(str), "missing": raw.isna().sum() + (tidy(raw) == "NULL").sum(),
                            "unique": df.nunique(), "min": df.min(numeric_only=True), "median": df.median(numeric_only=True),
                            "max": df.max(numeric_only=True), "skew": df.skew(numeric_only=True).round(2)})
    # Leakage evidence: a column only known later that changes the mean ADR a lot gives the answer away.
    later = {"RequiredCarParkingSpaces > 0": df.RequiredCarParkingSpaces > 0,
             "TotalOfSpecialRequests > 0": df.TotalOfSpecialRequests > 0,
             "BookingChanges > 0": df.BookingChanges > 0,
             "AssignedRoomType differs from ReservedRoomType": df.AssignedRoomType != df.ReservedRoomType,
             "ReservationStatus is not Check-Out": df.ReservationStatus != "Check-Out"}
    leakage = pd.DataFrame({name: [df.ADR[mask].mean(), df.ADR[~mask].mean()] for name, mask in later.items()},
                           index=["mean ADR if true", "mean ADR if false"]).T.round(1)

    quality.to_csv(OUT / "eda_quality.csv", header=False)
    summary.to_csv(OUT / "eda_summary.csv")
    leakage.to_csv(OUT / "eda_leakage.csv")
    df.select_dtypes("number").hist(bins=40, figsize=(16, 12))
    save("eda_histograms.png")
    _, ax = plt.subplots(1, 3, figsize=(16, 4))
    raw.boxplot(column="ADR", ax=ax[0])
    ax[0].set_title("ADR before cleaning (one 5,400 outlier)")
    df.groupby("ArrivalDateMonth").ADR.mean().reindex(calendar.month_name[1:]).plot.bar(
        ax=ax[1], title="Mean ADR by arrival month")
    df.groupby("ReservedRoomType").ADR.mean().sort_values().plot.barh(ax=ax[2], title="Mean ADR by room type")
    save("eda_adr.png")
    print(quality.to_string(), summary.to_string(), leakage.to_string(), sep="\n\n")
    print(f"\nTables and figures saved in {OUT}")
