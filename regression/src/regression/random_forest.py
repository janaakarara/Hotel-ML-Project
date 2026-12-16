"""Random Forest: the baseline model and the settings tried when tuning. Train: python main.py train random_forest"""
from sklearn.ensemble import RandomForestRegressor

from src.config import SEED

MODEL = RandomForestRegressor(random_state=SEED, n_jobs=-1)
GRID = {"n_estimators": [100, 300], "max_depth": [20, None], "min_samples_leaf": [1, 3]}
