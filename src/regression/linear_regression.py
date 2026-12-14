"""Linear Regression: the baseline model and the settings tried when tuning. Train: python main.py train linear_regression"""
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import HuberRegressor, LinearRegression, Ridge

# It learns log(1 + ADR): prices change by percentages, which a straight line fits better on a log scale.
MODEL = TransformedTargetRegressor(regressor=LinearRegression(), func=np.log1p, inverse_func=np.expm1,
                                   check_inverse=False)
# It has nothing to tune, so the tuned version is the same line fitted another way: Ridge (large weights penalized)
# or Huber (errors larger than epsilon counted less strongly, so a few unusual prices pull the line less).
GRID = {"regressor": [Ridge(alpha=alpha) for alpha in [0.01, 0.1, 1, 10, 100]]
        + [HuberRegressor(epsilon=epsilon, max_iter=5000) for epsilon in [1.1, 1.35, 1.75]]}
