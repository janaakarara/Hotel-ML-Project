from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from config import DROPPED_COLUMNS, DATA_FILE

UNDEFINED_DISTRIBUTION_CHANNEL = "Undefined"


class DropColumnsTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, columns: list[str]) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropColumnsTransformer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = sorted(set(self.columns) - set(X.columns))
        if missing:
            raise ValueError(f"Missing columns to drop: {missing}")
        return X.drop(columns=self.columns).copy()


class DropUndefinedDistributionChannelTransformer(
    BaseEstimator, TransformerMixin
):
    def fit(self, X: pd.DataFrame, y: Any = None) -> (
        "DropUndefinedDistributionChannelTransformer"
    ):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if "DistributionChannel" not in X.columns:
            raise ValueError("Missing required column: DistributionChannel")
        mask = X["DistributionChannel"].eq(UNDEFINED_DISTRIBUTION_CHANNEL)
        return X.loc[~mask].copy()


def build_preprocessing_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "drop_columns",
                DropColumnsTransformer(columns=DROPPED_COLUMNS),
            ),
            (
                "drop_undefined_distribution_channel",
                DropUndefinedDistributionChannelTransformer(),
            ),
        ]
    )


def preprocess(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply the sklearn preprocessing pipeline and return its summary."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")

    missing = sorted(
        (set(DROPPED_COLUMNS) | {"DistributionChannel"})
        - set(data.columns)
    )
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    original_rows, original_columns = data.shape
    undefined_rows = int(
        data["DistributionChannel"].eq(UNDEFINED_DISTRIBUTION_CHANNEL).sum()
    )

    pipeline = build_preprocessing_pipeline()
    result = pipeline.fit_transform(data).reset_index(drop=True)
    columns_after_drop = result.columns.tolist()

    summary = {
        "input": {"rows": original_rows, "columns": original_columns},
        "output": {"rows": len(result), "columns": len(result.columns)},
        "dropped_columns": DROPPED_COLUMNS,
        "undefined_distribution_channel_rows_removed": undefined_rows,
        "columns_after_drops": columns_after_drop,
        "verification": {
            "dropped_columns_absent": all(
                column not in result.columns for column in DROPPED_COLUMNS
            ),
            "undefined_rows_absent": not bool(
                result["DistributionChannel"]
                .eq(UNDEFINED_DISTRIBUTION_CHANNEL)
                .any()
            ),
        },
    }
    return result, summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply the sklearn H2 preprocessing pipeline."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(DATA_FILE),
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input dataset not found: {args.input}")

    raw = pd.read_csv(args.input)
    processed, summary = preprocess(raw)

    print(
        f"Preprocessed {len(raw):,} rows into {len(processed):,} rows "
        f"and {len(processed.columns)} columns."
    )
    print(f"Pipeline: {build_preprocessing_pipeline()}")


if __name__ == "__main__":
    main()
