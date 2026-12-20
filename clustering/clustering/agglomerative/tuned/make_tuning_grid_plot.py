"""Silhouette per k for every (linkage, metric) in tuning_grid.csv.

outputs/tuning_curves.png (older file) shows a raw-12D vs PCA-90 search with
selected k=2, which no longer matches run.py / results.txt (k=6, average, cosine).
This plot is drawn only from the current outputs/tuning_grid.csv.
"""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent / "outputs"
grid = pd.read_csv(OUT / "tuning_grid.csv")
grid["rejected"] = grid["rejected"].astype(bool)
chosen = (6, "average", "cosine")

fig, ax = plt.subplots(figsize=(10, 5.5))
for (linkage, metric), g in grid.groupby(["linkage", "metric"]):
    g = g.sort_values("k")
    ax.plot(g["k"], g["sil"], marker="o", lw=1.6, label=f"{linkage} ({metric})")
    bad = g[g["rejected"]]
    ax.scatter(bad["k"], bad["sil"], s=150, facecolors="none", edgecolors="red", linewidths=1.4, zorder=5)
row = grid[(grid.k == chosen[0]) & (grid.linkage == chosen[1]) & (grid.metric == chosen[2])].iloc[0]
ax.scatter([row.k], [row.sil], marker="*", s=420, color="#2e8b57", zorder=6, label="chosen: k=6, average, cosine")
ax.scatter([], [], s=150, facecolors="none", edgecolors="red", label="rejected (tiny cluster or copy of one column)")
ax.set_xlabel("k (number of clusters)")
ax.set_ylabel("silhouette on 10k sample (higher = better)")
ax.set_title("Agglomerative tuning: silhouette per k (12-D frequency input)")
ax.grid(alpha=0.25)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "tuning_grid_curves.png", dpi=150)
print("wrote", OUT / "tuning_grid_curves.png")
