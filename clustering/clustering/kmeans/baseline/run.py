import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

sys.path.insert(0, str(HERE.parents[1]))
import common as C

params = dict(
    n_clusters=3,
    init="k-means++",
    n_init=10,
    max_iter=300,
    random_state=C.SEED,
)
STABILITY_SEEDS = [0, 1, 2, 3, 4]

t0 = time.perf_counter()
model = KMeans(**params).fit(C.X)
fit_time = time.perf_counter() - t0
labels = model.labels_

joblib.dump(model, OUT / "kmeans_baseline_model.joblib")
np.save(OUT / "labels.npy", labels)

aris = [
    round(float(adjusted_rand_score(labels, KMeans(**{**params, "random_state": s}).fit(C.X).labels_)), 4)
    for s in STABILITY_SEEDS
]
extra = [
    f"inertia: {model.inertia_:.2f} | n_iter: {model.n_iter_} | fit time: {fit_time:.1f}s",
    f"seed ARI vs seed {C.SEED} ({STABILITY_SEEDS}): {aris} | mean: {np.mean(aris):.4f}",
]
# Writes internal metrics to results.txt + labels.npy; run clustering/make_profiles.py for post-hoc ADR/IsCanceled profiles.
C.write_results(OUT, "K-MEANS BASELINE (12-D)", str(params), labels, extra)

pca = PCA(n_components=2, random_state=C.SEED).fit(C.X)
p2 = pca.transform(C.X[C.SIL_IDX])
centers = pca.transform(model.cluster_centers_)
v1, v2 = pca.explained_variance_ratio_ * 100

plt.figure(figsize=(7, 6))
plt.scatter(p2[:, 0], p2[:, 1], s=3, c=labels[C.SIL_IDX], cmap="tab10")
plt.scatter(centers[:, 0], centers[:, 1], s=160, marker="X", c="black")
plt.title(f"K-Means baseline: 2-D PCA ({v1 + v2:.1f}% variance kept)")
plt.xlabel(f"PC1 ({v1:.1f}% variance)")
plt.ylabel(f"PC2 ({v2:.1f}% variance)")
plt.tight_layout()
plt.savefig(OUT / "pca.png", dpi=150)
plt.close()
