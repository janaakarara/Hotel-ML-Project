"""The PCA experiment: the tuned Linear Regression and Random Forest with and without PCA."""
import time

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_validate

from src.config import ART, CV_FOLDS, OUT, PCA_VARIANCE, save
from src.data.dataset import split
from src.features.engineering import INPUTS
from src.preprocessing.pipeline import pipeline
from src.tuning.train import SCORING


def pca():
    """Both models with the same CV folds, with and without PCA. Only an experiment: the test set is not used and
    the selected model does not change. Needs the tuned Linear Regression and Random Forest (python main.py train ...)."""
    train_rows, _ = split()
    X, y = train_rows[INPUTS], train_rows.ADR
    rows = []
    for name in ["linear_regression", "random_forest"]:
        model = joblib.load(ART / f"{name}_tuned.joblib").named_steps["model"]  # the best settings found by training
        for features in ["original", "PCA"]:
            pipe = pipeline(clone(model))
            if features == "PCA":  # between prep and model, so it is fitted on the training rows of each fold
                pipe.steps.insert(2, ("pca", PCA(n_components=PCA_VARIANCE)))  # the fewest components with 95% of the variance
            start = time.perf_counter()
            cv = cross_validate(pipe, X, y, cv=CV_FOLDS, scoring=SCORING)
            rows.append({"model": name, "features": features, "cv_MAE": -cv["test_MAE"].mean(),
                         "cv_RMSE": -cv["test_RMSE"].mean(), "cv_R2": cv["test_R2"].mean(),
                         "seconds": round(time.perf_counter() - start, 1)})
        joblib.dump(pipe.fit(X, y), ART / f"{name}_pca.joblib", compress=3)  # pipe is the PCA version here

    prepared = pipe[:2].transform(X)  # what PCA sees: the training rows after the features and prep steps
    curve = PCA().fit(prepared).explained_variance_ratio_.cumsum()  # share of the variance kept by the first k
    kept = pipe["pca"].n_components_
    table = pd.DataFrame(rows)
    table.insert(2, "columns", table.features.map({"original": prepared.shape[1], "PCA": kept}))
    table.to_csv(OUT / "pca_comparison.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(curve) + 1), curve)
    plt.axhline(PCA_VARIANCE, color="red", linestyle="--")
    plt.axvline(kept, color="gray", linestyle=":")
    plt.gca().set(xlabel="number of components", ylabel="share of the variance kept",
                  title=f"PCA: {kept} of {prepared.shape[1]} components keep {PCA_VARIANCE:.0%} of the variance")
    save("pca_explained_variance.png")
    print(table.round(3).to_string(index=False))
