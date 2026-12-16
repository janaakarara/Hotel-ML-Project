"""Train one model: the baseline and the tuned version (grid search), both scored and saved."""
import time

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_validate

from src.config import ART, CV_FOLDS, OUT
from src.data.dataset import split
from src.features.engineering import INPUTS
from src.preprocessing.pipeline import pipeline

SCORING = {"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error", "R2": "r2"}


def test_scores(model, test_rows):
    """Score a trained model on the test set."""
    predicted = model.predict(test_rows[INPUTS])
    mse = mean_squared_error(test_rows.ADR, predicted)
    return {"test_MAE": mean_absolute_error(test_rows.ADR, predicted), "test_MSE": mse, "test_RMSE": mse ** 0.5,
            "test_R2": r2_score(test_rows.ADR, predicted)}


def train(name, model, grid):
    """model and grid (the settings tried when tuning) come from the model's file in src/regression/.
    Baseline and tuned model (lowest CV MAE), both scored by 5-fold CV on the training set, saved, and then scored
    once on the test set. cv_MAE_std: how much the MAE changes from fold to fold. train_MAE: the error on the rows
    the model learned from (much smaller than cv_MAE = it memorizes)."""
    train_rows, test_rows = split()
    X, y = train_rows[INPUTS], train_rows.ADR

    start = time.perf_counter()
    cv = cross_validate(pipeline(model), X, y, cv=CV_FOLDS, scoring=SCORING, return_train_score=True)
    baseline = {"version": "baseline", "settings": "defaults", "cv_MAE": -cv["test_MAE"].mean(),
                "cv_MAE_std": cv["test_MAE"].std(), "train_MAE": -cv["train_MAE"].mean(),
                "cv_RMSE": -cv["test_RMSE"].mean(), "cv_R2": cv["test_R2"].mean(),
                "seconds": round(time.perf_counter() - start, 1)}
    baseline_model = pipeline(clone(model)).fit(X, y)  # the baseline trained on all training rows
    baseline |= test_scores(baseline_model, test_rows)

    start = time.perf_counter()
    search = GridSearchCV(pipeline(model), {"model__" + key: values for key, values in grid.items()},
                          cv=CV_FOLDS, scoring=SCORING, refit="MAE", return_train_score=True).fit(X, y)  # refit: the best settings on all training rows
    seconds = round(time.perf_counter() - start, 1)
    found = pd.DataFrame(search.cv_results_)
    tried = pd.DataFrame({"settings": found.params.astype(str).str.replace("model__", ""),
                          "cv_MAE": -found.mean_test_MAE, "cv_MAE_std": found.std_test_MAE,
                          "train_MAE": -found.mean_train_MAE, "cv_RMSE": -found.mean_test_RMSE,
                          "cv_R2": found.mean_test_R2, "rank": found.rank_test_MAE})
    best = tried.loc[search.best_index_].drop("rank")
    tuned = {"version": "tuned", **best, "seconds": seconds, **test_scores(search, test_rows)}

    OUT.mkdir(exist_ok=True)
    ART.mkdir(exist_ok=True)
    results = pd.DataFrame([baseline, tuned])
    results.insert(0, "model", name)
    results.to_csv(OUT / f"{name}_results.csv", index=False)
    tried.to_csv(OUT / f"{name}_search.csv", index=False)
    joblib.dump(baseline_model, ART / f"{name}_baseline.joblib", compress=3)
    joblib.dump(search.best_estimator_, ART / f"{name}_tuned.joblib", compress=3)
    print(results.round(3).to_string(index=False), "\n")
