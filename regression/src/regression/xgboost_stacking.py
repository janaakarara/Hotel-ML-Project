"""XGBoost stacking ensemble: MSE + MAE + deep regularized XGBoost combined by a meta-learner.
Train: python main.py train xgboost_stacking
"""
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from xgboost import XGBRegressor

from src.config import SEED

# Base estimators run inside the shared pipeline() in train.py, so they receive the
# already-preprocessed 159-column array (do not wrap them in pipeline() again).
ESTIMATORS = [
    ("xgb_mse", XGBRegressor(
        n_estimators=300, max_depth=8, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=1,
        tree_method="hist", random_state=SEED, n_jobs=-1,
    )),
    ("xgb_mae", XGBRegressor(
        n_estimators=300, max_depth=8, learning_rate=0.08,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=1,
        objective="reg:absoluteerror",
        tree_method="hist", random_state=SEED, n_jobs=-1,
    )),
    ("xgb_deep_reg", XGBRegressor(
        n_estimators=300, max_depth=10, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
        reg_alpha=1.0, reg_lambda=2.0,
        tree_method="hist", random_state=SEED, n_jobs=-1,
    )),
]

# cv=3 keeps internal out-of-fold stacking fast while train.py still runs 5-fold outer CV.
MODEL = StackingRegressor(
    estimators=ESTIMATORS,
    final_estimator=Ridge(alpha=1.0, random_state=SEED),
    cv=3,
)

# Compare L2 blending (Ridge) against MAE-robust blending (HuberRegressor) as the meta-model.
GRID = {
    "final_estimator": [
        Ridge(alpha=1.0, random_state=SEED),
        Ridge(alpha=100.0, random_state=SEED),
        HuberRegressor(max_iter=500),
    ],
}
