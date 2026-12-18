"""Compare the trained models, pick the one to deploy and draw which inputs matter."""
import joblib
import matplotlib.pyplot as plt
import pandas as pd

from src.config import ART, OUT, save
from src.data.dataset import split
from src.features.engineering import INPUTS


def compare(names):
    """The selected model: the tuned one with the lowest cross-validated MAE. The test set never chooses."""
    results = pd.concat([pd.read_csv(OUT / f"{name}_results.csv") for name in names], ignore_index=True)
    results["selected"] = results.index == results[results.version == "tuned"].cv_MAE.idxmin()
    results.to_csv(OUT / "comparison.csv", index=False)
    best = results[results.selected].iloc[0]

    results.pivot(index="model", columns="version", values="cv_MAE").plot.bar(
        rot=30, figsize=(9, 5), title="Cross-validated MAE, baseline vs tuned (lower is better)")
    save("baseline_vs_tuned.png")
    _, test_rows = split()
    predicted = joblib.load(ART / f"{best.model}_tuned.joblib").predict(test_rows[INPUTS])
    _, ax = plt.subplots(1, 3, figsize=(18, 5))
    ax[0].scatter(test_rows.ADR, predicted, s=3, alpha=0.3)
    ax[0].plot([0, 500], [0, 500], color="red")  # points on the red line = perfect predictions
    ax[0].set(xlabel="real ADR", ylabel="predicted ADR", title=f"{best.model} (tuned) on the test set")
    ax[1].hist(test_rows.ADR - predicted, bins=60)
    ax[1].set(xlabel="real - predicted ADR", title="Errors on the test set")
    ax[2].scatter(predicted, test_rows.ADR - predicted, s=3, alpha=0.3)
    ax[2].axhline(0, color="red")  # points on the red line = perfect predictions
    ax[2].set(xlabel="predicted ADR", ylabel="real - predicted ADR", title="Residuals on the test set")
    save("selected_model_test.png")
    importance(names)

    print(results.round(3).to_string(index=False))
    print(f"\nSelected: {best.model} (tuned), the lowest cross-validated MAE ({best.cv_MAE:.3f}). "
          f"Test: MAE {best.test_MAE:.3f}, RMSE {best.test_RMSE:.3f}, R2 {best.test_R2:.3f}")


def _importances(pipe, train_rows):
    """Extract per-feature importance values from a fitted pipeline (linear, tree, or stacking)."""
    model = getattr(pipe["model"], "regressor_", pipe["model"])  # Linear Regression is inside the log wrapper
    if hasattr(model, "coef_"):
        return abs(model.coef_) * pipe[:2].transform(train_rows[INPUTS]).std(axis=0)
    if hasattr(model, "final_estimator_") and hasattr(model, "estimators_"):
        # StackingRegressor: weight each base estimator's importances by its meta-model weight.
        # Random Forest also has estimators_, so final_estimator_ is what tells the two apart.
        meta_coef = getattr(model.final_estimator_, "coef_", None)
        base_weights = abs(meta_coef[:len(model.estimators_)]) if meta_coef is not None else [1.0] * len(model.estimators_)
        total = sum(base_weights) or 1.0
        return sum((w / total) * est.feature_importances_ for w, est in zip(base_weights, model.estimators_))
    return model.feature_importances_


def importance(names):
    """The 10 inputs that matter most to each model. Linear Regression: the size of the weight x the spread of the
    column, so a rare category with a big weight does not look important. The trees: the model's own importances."""
    train_rows, _ = split()
    _, ax = plt.subplots(len(names), 2, figsize=(14, 4 * len(names)), squeeze=False)
    for i, name in enumerate(names):
        for j, version in enumerate(["baseline", "tuned"]):
            pipe = joblib.load(ART / f"{name}_{version}.joblib")
            values = _importances(pipe, train_rows)
            columns = [column.split("__")[1] for column in pipe["prep"].get_feature_names_out()]
            pd.Series(values, index=columns).nlargest(10)[::-1].plot.barh(ax=ax[i, j], title=f"{name} ({version})")
    save("feature_importance.png")
