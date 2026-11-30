"""XGBoost: the baseline model and the settings tried when tuning. Train: python main.py train xgboost"""
from xgboost import XGBRegressor

from src.config import SEED

MODEL = XGBRegressor(random_state=SEED, n_jobs=-1, tree_method="hist")
GRID = {
    "n_estimators": [100, 300],
    "learning_rate": [0.05, 0.1],
    "max_depth": [6, 8],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8],
    "min_child_weight": [1, 3],
}
