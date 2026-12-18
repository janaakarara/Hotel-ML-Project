import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score
from sklearn.mixture import GaussianMixture

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

sys.path.insert(0, str(HERE.parents[1]))
import common as C

X, SEED = C.X, C.SEED
K_RANGE = range(2, 13)
COV_TYPES = ["full", "tied", "diag", "spherical"]
REG_COVARS = [1e-6, 1e-4, 1e-2, 1e-1]
MIN_SHARE = 2.0
SHORTLIST = 6
STAB_SEEDS = [1, 2, 3, 4, 5]


def fit_gmm(k, cov, reg, n_init, seed=SEED, max_iter=300):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return GaussianMixture(
            n_components=k,
            covariance_type=cov,
            reg_covar=reg,
            n_init=n_init,
            init_params="k-means++",
            max_iter=max_iter,
            random_state=seed,
        ).fit(X)


def eval_grid(k, cov, reg):
    gmm = fit_gmm(k, cov, reg, n_init=3)
    lab = gmm.predict(X)
    counts = np.bincount(lab, minlength=k)
    min_share = float(counts.min() / len(X) * 100)
    dep = C.dependence(lab)
    # NMI/ARI check (C.is_single_column) rejects trivial splits dominated by a single feature.
    valid = bool(
        gmm.converged_
        and (counts > 0).all()
        and min_share >= MIN_SHARE
        and not C.is_single_column(dep)
    )
    return {
        "k": k,
        "covariance_type": cov,
        "reg_covar": reg,
        "bic": round(float(gmm.bic(X)), 2),
        "silhouette": round(C.common_silhouette(lab), 4),
        "davies_bouldin": round(float(davies_bouldin_score(X, lab)), 4) if (counts > 0).sum() >= 2 else np.nan,
        "min_share_pct": round(min_share, 2),
        "max_nmi": round(dep["nmi"], 3),
        "max_nmi_col": dep["nmi_col"],
        "converged": bool(gmm.converged_),
        "valid": valid,
    }


def eval_shortlist(k, cov, reg):
    gmm = fit_gmm(k, cov, reg, n_init=10)
    lab = gmm.predict(X)
    aris = [adjusted_rand_score(lab, fit_gmm(k, cov, reg, n_init=3, seed=s).predict(X)) for s in STAB_SEEDS]
    return {
        "k": k,
        "covariance_type": cov,
        "reg_covar": reg,
        "bic": round(float(gmm.bic(X)), 2),
        "silhouette": round(C.common_silhouette(lab), 4),
        "davies_bouldin": round(float(davies_bouldin_score(X, lab)), 4),
        "stability_ari": round(float(np.mean(aris)), 4),
    }


def main():
    grid = [(k, cov, reg) for cov in COV_TYPES for reg in REG_COVARS for k in K_RANGE]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        rows = Parallel(n_jobs=-1)(delayed(eval_grid)(k, cov, reg) for k, cov, reg in grid)
    search = pd.DataFrame(rows)
    search.to_csv(OUT / "clustering_gmm_tuning_search.csv", index=False)

    bic_choice = search[search["valid"]].sort_values("bic").groupby("k", as_index=False).first()
    top = bic_choice.sort_values("silhouette", ascending=False).head(SHORTLIST)

    with parallel_config(backend="loky", inner_max_num_threads=1):
        srows = Parallel(n_jobs=-1)(
            delayed(eval_shortlist)(int(r.k), r.covariance_type, float(r.reg_covar)) for r in top.itertuples()
        )
    shortlist = pd.DataFrame(srows).sort_values(["silhouette", "davies_bouldin"], ascending=[False, True])
    shortlist.to_csv(OUT / "clustering_gmm_tuning_shortlist.csv", index=False)

    stable = shortlist[shortlist["stability_ari"] >= C.STAB_MIN]
    best = (stable if not stable.empty else shortlist.sort_values("stability_ari", ascending=False)).iloc[0]
    k, cov, reg = int(best.k), best.covariance_type, float(best.reg_covar)

    model = fit_gmm(k, cov, reg, n_init=20, max_iter=500)
    labels = model.predict(X)
    joblib.dump(model, OUT / "gmm_tuned_model.joblib")
    np.save(OUT / "labels.npy", labels)

    extra = [f"stability ARI ({len(STAB_SEEDS)} seeds): {best.stability_ari:.3f}"]
    if stable.empty:
        extra.append("WARNING: no shortlisted model reached stability 0.8; most stable one reported.")
    # Writes internal metrics to results.txt + labels.npy; run clustering/make_profiles.py for post-hoc ADR/IsCanceled profiles.
    C.write_results(OUT, "GMM TUNED (12-D)", f"k={k}, covariance_type={cov}, reg_covar={reg:g}", labels, extra)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    best_per_cov = search[search["valid"]].sort_values("bic").groupby(["covariance_type", "k"], as_index=False).first()
    for c_type, g in best_per_cov.groupby("covariance_type"):
        g = g.sort_values("k")
        a1.plot(g["k"], g["bic"], marker="o", label=c_type)
        a2.plot(g["k"], g["silhouette"], marker="o", label=c_type)
    for ax in (a1, a2):
        ax.axvline(k, color="black", ls="--", lw=1)
        ax.set_xlabel("k")
        ax.legend(fontsize=8)
    a1.set_title("BIC vs k (lower = better)")
    a2.set_title("Silhouette vs k (higher = better)")
    fig.tight_layout()
    fig.savefig(OUT / "clustering_gmm_tuning_curves.png", dpi=140)
    plt.close(fig)

    pca = PCA(n_components=2, random_state=SEED).fit(X)
    p2 = pca.transform(X[C.SIL_IDX])
    v1, v2 = pca.explained_variance_ratio_ * 100

    plt.figure(figsize=(7, 6))
    plt.scatter(p2[:, 0], p2[:, 1], s=3, c=labels[C.SIL_IDX], cmap="tab10")
    plt.title(f"GMM tuned (k={k}, {cov}, reg={reg:g}): 2-D PCA ({v1 + v2:.1f}% variance kept)")
    plt.xlabel(f"PC1 ({v1:.1f}% variance)")
    plt.ylabel(f"PC2 ({v2:.1f}% variance)")
    plt.tight_layout()
    plt.savefig(OUT / "pca.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
