"""GMM (tuned) soft-clustering view: cluster densities on PC1 + posterior pies.

Run once to (re)build the data and the PNG:
    python clustering/clustering/gmm/soft_clustering.py

The UI imports `draw()` and `load_posteriors()` and redraws live (new random
bookings on a button press) from the saved CSV, so no model has to be loaded.
"""
import json
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
CLUSTERING_ROOT = HERE.parents[1]
FREQ_CSV = CLUSTERING_ROOT / "data" / "processed" / "h2_clustering_stage5_frequency.csv"
OUT = HERE / "tuned" / "outputs"
POSTERIORS_CSV = OUT / "soft_clustering_posteriors.csv"
PNG = OUT / "gmm_soft_clustering_pc1.png"
META = OUT / "gmm_tuned_metadata.json"

SEED = 42
MIXED_BELOW = 0.90  # a booking is "mixed" when its top posterior is under this
BG, FG, MUTED = "#0b0b0d", "#f2f2f2", "#9a9aa2"

# Names are from the cluster descriptions in tuned/outputs/results.txt.
NAMES = {0: "Solo/Short", 1: "Families", 2: "Meal SC", 3: "Early Leisure", 4: "Offline/Party"}
COLORS = {0: "#3b6cf0", 1: "#12906a", 2: "#d98a14", 3: "#e03c3c", 4: "#9a45e0"}


def build() -> pd.DataFrame:
    """Refit the tuned GMM (same settings as tuned/run.py) and save posteriors."""
    settings = json.loads(META.read_text(encoding="utf-8"))["selected"]
    X = pd.read_csv(FREQ_CSV).to_numpy(dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gmm = GaussianMixture(
            n_components=settings["n_components"],
            covariance_type=settings["covariance_type"],
            reg_covar=settings["reg_covar"],
            n_init=settings["n_init"],
            init_params=settings["init_params"],
            max_iter=settings["max_iter"],
            random_state=SEED,
        ).fit(X)
    post = gmm.predict_proba(X)
    labels = post.argmax(axis=1)

    # Match the freshly fitted component order to the saved tuned labels.
    saved = np.load(OUT / "labels.npy")
    remap = {}
    for k in range(post.shape[1]):
        remap[k] = int(np.bincount(saved[labels == k], minlength=post.shape[1]).argmax())
    if len(set(remap.values())) != len(remap):
        raise SystemExit("could not match refitted components to saved labels")
    order = np.argsort([remap[k] for k in range(post.shape[1])])
    post = post[:, order]
    labels = post.argmax(axis=1)
    agree = float((labels == saved).mean())

    pca = PCA(n_components=2, random_state=0).fit(X)
    pc1 = pca.transform(X)[:, 0]
    df = pd.DataFrame(post, columns=[f"p{k}" for k in range(post.shape[1])])
    df.insert(0, "pc1", pc1)
    df["cluster"] = labels
    df.attrs["pc1_var"] = float(pca.explained_variance_ratio_[0])
    df.attrs["agree_with_saved_labels"] = agree
    df.round({"pc1": 4, **{f"p{k}": 4 for k in range(post.shape[1])}}).to_csv(
        POSTERIORS_CSV, index=False
    )
    return df


def load_posteriors() -> pd.DataFrame:
    return pd.read_csv(POSTERIORS_CSV)


def pc1_variance_pct() -> float:
    X = pd.read_csv(FREQ_CSV).to_numpy(dtype=float)
    return float(PCA(n_components=1, random_state=0).fit(X).explained_variance_ratio_[0] * 100)


def mixed_share(df: pd.DataFrame) -> float:
    pcols = [c for c in df.columns if c[0] == "p" and c[1:].isdigit()]
    return float((df[pcols].max(axis=1) < MIXED_BELOW).mean() * 100)


def pick_bookings(df: pd.DataFrame, n: int = 12, seed: int = SEED) -> pd.DataFrame:
    """One real booking near each of n evenly spaced PC1 quantiles, left to right."""
    rng = np.random.default_rng(seed)
    ordered = df.sort_values("pc1").reset_index(drop=True)
    picks = []
    for q in np.linspace(0.03, 0.97, n):
        centre = int(q * (len(ordered) - 1))
        lo, hi = max(centre - 150, 0), min(centre + 150, len(ordered) - 1)
        picks.append(ordered.iloc[int(rng.integers(lo, hi + 1))])
    return pd.DataFrame(picks).reset_index(drop=True)


def draw(df: pd.DataFrame, picks: pd.DataFrame | None = None, pc1_var_pct: float = 17.6):
    pcols = [c for c in df.columns if c[0] == "p" and c[1:].isdigit()]
    k = len(pcols)
    if picks is None:
        picks = pick_bookings(df)
    shares = df["cluster"].value_counts(normalize=True).sort_index()

    fig, ax = plt.subplots(figsize=(11.5, 6.4), facecolor=BG)
    ax.set_facecolor(BG)

    pc1 = df["pc1"].to_numpy()
    xs = np.linspace(pc1.min() - 0.5, pc1.max() + 0.5, 600)
    curves = {}
    for c in range(k):
        v = pc1[df["cluster"].to_numpy() == c]
        curves[c] = shares[c] * norm.pdf(xs, v.mean(), v.std())
    ymax = max(y.max() for y in curves.values())

    # Largest curve first so the small ones stay visible on top.
    for c in sorted(curves, key=lambda c: -curves[c].max()):
        ax.fill_between(xs, curves[c], color=COLORS[c], alpha=0.30, lw=0)
        ax.plot(xs, curves[c], color=COLORS[c], lw=2.2)
        peak = int(curves[c].argmax())
        ax.text(xs[peak], curves[c][peak] + ymax * 0.025, f"C{c}", color=COLORS[c],
                ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.axhline(0, color="#777", lw=1.2)
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(-ymax * 0.08, ymax * 1.14)
    ax.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.30)

    # Pies: one small square axes per booking (figure coordinates keep them round),
    # evenly spaced under the curves and ordered by PC1.
    n = len(picks)
    fw, fh = fig.get_size_inches()
    d = 0.068  # diameter as a fraction of figure width
    for i, (_, row) in enumerate(picks.iterrows()):
        probs = np.array([row[p] for p in pcols], dtype=float)
        cx = 0.02 + 0.96 * (i + 0.5) / n
        pax = fig.add_axes([cx - d / 2, 0.205, d, d * fw / fh])
        keep = probs >= 1e-3
        pax.pie(probs[keep], colors=[COLORS[c] for c in np.flatnonzero(keep)], startangle=90,
                counterclock=False, wedgeprops={"edgecolor": "white", "linewidth": 1.0})
        pax.set_aspect("equal")

    mixed = mixed_share(df)
    fig.text(0.02, 0.965, f"GMM Tuned (k=5, spherical, reg=1e-4): projected on PC1 ({pc1_var_pct:.1f}% var)",
             color=FG, fontsize=14, fontweight="bold", ha="left", va="top")
    fig.text(0.02, 0.915,
             f"5 Gaussian segments with soft-clustering overlap ({mixed:.0f}% of bookings have "
             f"a top posterior below {MIXED_BELOW:.0%})",
             color=MUTED, fontsize=10.5, ha="left", va="top")
    fig.text(0.5, 0.14, "Each circle = one real booking's posterior probability over the 5 clusters, left to right by PC1",
             color=MUTED, fontsize=10, ha="center")
    order = sorted(range(k), key=lambda c: -shares[c])
    handles = [plt.Line2D([0], [0], marker="o", ls="", color=COLORS[c], ms=9) for c in order]
    labels = [f"C{c}: {NAMES.get(c, '')} ({shares[c]*100:.1f}%)" for c in order]
    fig.legend(handles, labels, loc="lower center", ncol=k, frameon=False, labelcolor=FG,
               fontsize=10, bbox_to_anchor=(0.5, 0.02), handletextpad=0.3, columnspacing=1.4)
    return fig


def main() -> None:
    df = build()
    print(f"refit agrees with saved tuned labels on {df.attrs['agree_with_saved_labels']:.4f} of rows")
    print(f"PC1 variance: {df.attrs['pc1_var']*100:.2f}% | mixed share (<{MIXED_BELOW}): {mixed_share(df):.1f}%")
    fig = draw(df, pc1_var_pct=df.attrs["pc1_var"] * 100)
    fig.savefig(PNG, dpi=160, facecolor=BG)
    plt.close(fig)
    print("wrote", PNG)
    print("wrote", POSTERIORS_CSV)


if __name__ == "__main__":
    main()
