"""The pipeline every model uses: extra features -> preprocessing -> the model."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import RARE_SHARE
from src.features.engineering import CATEGORICAL, EXTRA, NUMERIC, add_features


def pipeline(model):
    """Extra features -> fill gaps and scale the numbers, one 0/1 column per category -> the model.
    What learns from data (medians, scaling, category lists) is fitted on training rows only, also in every CV fold."""
    numbers = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    # Rare categories (under RARE_SHARE of the training rows) share one "infrequent" column; so does a category never seen.
    text = make_pipeline(SimpleImputer(strategy="constant", fill_value="Unknown"),
                         OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=RARE_SHARE, sparse_output=False))
    prep = ColumnTransformer([("numbers", numbers, NUMERIC + EXTRA), ("text", text, CATEGORICAL)])
    return Pipeline([("features", FunctionTransformer(add_features)), ("prep", prep), ("model", model)])
