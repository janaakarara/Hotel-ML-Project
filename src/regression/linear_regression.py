"""Linear Regression: the baseline model and the settings tried when tuning. Train: python main.py train linear_regression"""
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge

# It learns log(1 + ADR): prices change by percentages, which a straight line fits better on a log scale.
MODEL = TransformedTargetRegressor(regressor=LinearRegression(), func=np.log1p, inverse_func=np.expm1,
                                   check_inverse=False)
# It has nothing to tune, so the tuned version is Ridge (the same line, large weights penalized).
GRID = {"regressor": [Ridge()], "regressor__alpha": [0.01, 0.1, 1, 10, 100]}
