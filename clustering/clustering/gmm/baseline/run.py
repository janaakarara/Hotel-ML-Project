import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

sys.path.insert(0, str(HERE.parents[1]))
import common as C

params = dict(
    n_components=3,
    covariance_type="full",
    reg_covar=1e-6,
    n_init=1,
    init_params="kmeans",
    max_iter=100,
    random_state=C.SEED,
)

t0 = time.perf_counter()
model = GaussianMixture(**params).fit(C.X)
fit_time = time.perf_counter() - t0
joblib.dump(model, OUT / "gmm_baseline_model.joblib")

labels = model.predict(C.X)
probs = model.predict_proba(C.X)
np.save(OUT / "labels.npy", labels)

extra = [
    f"BIC: {model.bic(C.X):.1f} | AIC: {model.aic(C.X):.1f} | converged: {model.converged_} (n_iter {model.n_iter_}) | fit time: {fit_time:.1f}s",
    f"mean max posterior: {probs.max(axis=1).mean():.3f}",
]
# Writes internal metrics to results.txt + labels.npy; run clustering/make_profiles.py for post-hoc ADR/IsCanceled profiles.
C.write_results(OUT, "GMM BASELINE (12-D)", str(params), labels, extra)

pca = PCA(n_components=2, random_state=C.SEED).fit(C.X)
p2 = pca.transform(C.X[C.SIL_IDX])
v1, v2 = pca.explained_variance_ratio_ * 100

plt.figure(figsize=(7, 6))
plt.scatter(p2[:, 0], p2[:, 1], s=3, c=labels[C.SIL_IDX], cmap="tab10")
plt.title(f"GMM baseline: 2-D PCA ({v1 + v2:.1f}% variance kept)")
plt.xlabel(f"PC1 ({v1:.1f}% variance)")
plt.ylabel(f"PC2 ({v2:.1f}% variance)")
plt.tight_layout()
plt.savefig(OUT / "pca.png", dpi=150)
plt.close()
