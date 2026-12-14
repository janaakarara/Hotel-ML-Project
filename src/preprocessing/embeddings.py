"""Custom preprocessing for the embedding neural network.

The shared `src/preprocessing/pipeline.py` one-hot encodes every category, which is right
for linear/RF/XGBoost but wrong for an embedding layer: it would turn 9 categorical
columns into ~134 sparse 0/1 columns. This transformer instead outputs one wide numeric
array with a fixed layout:

    [ imputed + scaled numeric columns | integer category codes ... ]

so the model can split the array with `n_numeric_`, feed the numeric half to its MLP and
the code half to `nn.Embedding` tables. The existing preprocessing files are untouched.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from src.features.engineering import CATEGORICAL, EXTRA, NUMERIC


class EmbeddingPreprocessor(BaseEstimator, TransformerMixin):
    """Numeric -> scaled floats; categorical -> small integer codes; concatenated in one array."""

    def __init__(self, numeric=None, categorical=None):
        self.numeric = numeric
        self.categorical = categorical

    def fit(self, X, y=None):
        self.numeric_ = list(NUMERIC + EXTRA if self.numeric is None else self.numeric)
        self.categorical_ = list(CATEGORICAL if self.categorical is None else self.categorical)

        self.num_imputer_ = SimpleImputer(strategy="median").fit(X[self.numeric_])
        self.num_scaler_ = StandardScaler().fit(self.num_imputer_.transform(X[self.numeric_]))

        self.cat_imputer_ = SimpleImputer(strategy="constant", fill_value="Unknown").fit(X[self.categorical_])
        categories = self.cat_imputer_.transform(X[self.categorical_]).astype(object)
        self.ordinal_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(categories)

        # Codes are stored shifted by +1 so an unseen category (-1 in transform) becomes 0.
        # Vocabulary sizes are the maximum shifted code + 1.
        codes = self.ordinal_.transform(categories) + 1
        self.cardinalities_ = (codes.max(axis=0).astype(int) + 1).tolist()
        self.n_numeric_ = len(self.numeric_)
        return self

    def transform(self, X):
        numeric = self.num_scaler_.transform(self.num_imputer_.transform(X[self.numeric_]))
        categories = self.cat_imputer_.transform(X[self.categorical_]).astype(object)
        codes = self.ordinal_.transform(categories) + 1  # -1 (unseen) -> 0
        return np.hstack([numeric, codes.astype(float)])

    def get_feature_names_out(self, input_features=None):
        return np.array([f"numbers__{name}" for name in self.numeric_]
                        + [f"text__{name}" for name in self.categorical_])
