"""The group check: the trained models' settings scored on folds that keep similar bookings together."""
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, cross_validate

from src.config import ART, CV_FOLDS, OUT
from src.data.dataset import split
from src.features.engineering import INPUTS
from src.tuning.train import SCORING

SIMILAR = ["Agent", "ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth", "ReservedRoomType"]


def group(names):
    """Bookings with the same agent, arrival date and room type often have close prices. Here they are always in the
    same fold, so no model is scored on a booking similar to one it learned from. Only a check: the test set is not
    used and the selected model does not change. Needs the trained models (python main.py train ...)."""
    train_rows, _ = split()
    X, y = train_rows[INPUTS], train_rows.ADR
    folds = list(GroupKFold(CV_FOLDS).split(X, y, train_rows.groupby(SIMILAR).ngroup()))
    rows = []
    for name in names:
        normal = pd.read_csv(OUT / f"{name}_results.csv", index_col="version").cv_MAE
        for version in ["baseline", "tuned"]:
            model = clone(joblib.load(ART / f"{name}_{version}.joblib"))  # the same settings, not trained yet
            cv = cross_validate(model, X, y, cv=folds, scoring=SCORING)
            rows.append({"model": name, "version": version, "normal_cv_MAE": normal[version],
                         "group_cv_MAE": -cv["test_MAE"].mean(), "group_cv_MAE_std": cv["test_MAE"].std(),
                         "group_cv_RMSE": -cv["test_RMSE"].mean(), "group_cv_R2": cv["test_R2"].mean()})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "group_check.csv", index=False)
    print(table.round(3).to_string(index=False))
