import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NUMERIC = ["Adults", "LeadTime_yj", "StaysInWeekNights_yj", "StaysInWeekendNights_sqrt", "HasChildren"]
CATEGORICAL = ["MarketSegment", "Meal", "Country", "CustomerType", "ReservedRoomType"]
BLUE, GREEN, AMBER = "#2F5DA8", "#2E8B57", "#C77D2E"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/processed/h2_clustering_stage5_frequency.csv")
    ap.add_argument("--tag", default="frequency")
    a = ap.parse_args()
    out = Path("outputs/05_encoding_balance")
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.input)
    groups = {c: [c] for c in NUMERIC}
    groups["ArrivalMonth (sin+cos)"] = ["ArrivalMonth_sin", "ArrivalMonth_cos"]
    for c in CATEGORICAL:
        groups[c + " (frequency)"] = [c]

    rows = []
    for g, cols in groups.items():
        kind = "frequency" if g.endswith("(frequency)") else "numeric"
        rows.append((g, kind, len(cols), float(df[cols].var(ddof=0).sum())))
    tab = pd.DataFrame(rows, columns=["group", "kind", "n_columns", "variance"])
    tab["share_pct"] = tab.variance / tab.variance.sum() * 100
    fair = 100 / len(tab)
    tab["vs_fair_share"] = tab.share_pct / fair
    tab = tab.sort_values("share_pct", ascending=False).reset_index(drop=True)
    tab.round(3).to_csv(out / f"stage5a_balance_{a.tag}.csv", index=False)

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    y = np.arange(len(tab))[::-1]
    colors = [AMBER if k == "frequency" else GREEN if g.startswith("ArrivalMonth") else BLUE
              for g, k in zip(tab.group, tab.kind)]
    ax.barh(y, tab.share_pct, color=colors)
    ax.axvline(fair, color="black", ls="--", lw=1.2)
    ax.text(fair + .15, len(tab) - .35, f"fair share = {fair:.1f}%", fontsize=9)
    for yi, r in zip(y, tab.itertuples()):
        ax.text(r.share_pct + .2, yi, f"{r.share_pct:.1f}%", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(tab.group)
    ax.set_xlim(0, 25)
    ax.set_xlabel("% of the total distance this feature group controls")
    ax.set_title("Feature balance (frequency encoding): share of distance per feature group", loc="left", fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / f"stage5a_balance_{a.tag}.png", bbox_inches="tight", dpi=130); plt.close(fig)

    print(tab[["group", "n_columns", "share_pct", "vs_fair_share"]].round(2).to_string(index=False))
    print(f"\nfair share {fair:.1f}%")


if __name__ == "__main__":
    main()
