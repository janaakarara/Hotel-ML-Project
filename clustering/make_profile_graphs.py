from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"kmeans": "K-Means", "agglomerative": "Agglomerative", "dbscan": "DBSCAN", "gmm": "GMM"}
COLORS = ["#2F5DA8", "#2E8B57", "#C8433B", "#C77D2E", "#7B5EA7", "#2A9DA8", "#B5A33A", "#A0527C", "#5E7F3A", "#4C6A92"]
NOISE = "#9A9A9A"
MAX_BARS = 10
PANELS = [("share_pct", "Cluster share (% of bookings)"),
          ("lead_time_mean", "Mean lead time (days)"),
          ("nights_mean", "Mean total stay (nights)"),
          ("pct_children", "Bookings with children (%)"),
          ("posthoc_adr_mean", "Post-hoc mean ADR (EUR)"),
          ("posthoc_cancel_rate_pct", "Post-hoc cancellation rate (%)")]


def draw(csv_path):
    model, variant = csv_path.parts[-4], csv_path.parts[-3]
    df = pd.read_csv(csv_path)
    missing = [c for c, _ in PANELS if c not in df.columns]
    if missing:
        print(f"skip {model}/{variant}: missing columns {missing} (run clustering/make_profiles.py first)")
        return
    total = int((df["cluster"] != -1).sum())
    main = df[df["cluster"] != -1].nlargest(MAX_BARS, "rows").sort_values("cluster")
    show = pd.concat([main, df[df["cluster"] == -1]])
    labels = ["noise" if c == -1 else f"C{int(c)}" for c in show["cluster"]]
    colors = [NOISE if c == -1 else COLORS[int(c) % len(COLORS)] for c in show["cluster"]]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (col, title) in zip(axes.ravel(), PANELS):
        vals = show[col].astype(float).values
        ax.bar(labels, vals, color=colors, edgecolor="black", linewidth=.8)
        top = max(vals.max(), 1e-9)
        for i, v in enumerate(vals):
            ax.text(i, v + top * .015, f"{v:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_ylim(0, top * 1.18)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    note = f" (showing the {len(main)} largest of {total:,} clusters)" if total > MAX_BARS else ""
    fig.suptitle(f"{NAMES.get(model, model)} {variant} (12-D frequency, {total} clusters{note}): cluster profiles\n"
                 "(ADR and cancellation were NOT used for clustering; shown only to describe the clusters)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, .93))
    out = csv_path.parent / "cluster_profiles.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print("wrote", out.relative_to(ROOT))


def main():
    files = sorted((ROOT / "clustering").glob("*/*/outputs/cluster_profiles.csv"))
    if not files:
        raise SystemExit("no cluster_profiles.csv found: run clustering/make_profiles.py first")
    for p in files:
        draw(p)


if __name__ == "__main__":
    main()
