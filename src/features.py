"""Turn raw customer columns into numbers a model can use."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return X (the model inputs) and y (the 0/1 answer)."""
    return df[config.FEATURES], df[config.TARGET]


def build_preprocessor(features: list[str] | None = None) -> ColumnTransformer:
    """Scale the numeric columns and one-hot encode the categorical ones.

    features lists the columns to use (default: config.FEATURES). Others are ignored.

    drop="first" removes one category per column, which becomes the reference group.
    An unknown category raises an error, which is safer than silently guessing.
    """
    features = config.FEATURES if features is None else features
    numeric = [c for c in features if c in config.NUMERIC_COLUMNS]
    categorical = [c for c in features if c in config.ALLOWED_CATEGORIES]
    categories = [sorted(config.ALLOWED_CATEGORIES[c]) for c in categorical]
    return ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric),
            (
                "categorical",
                OneHotEncoder(categories=categories, drop="first", sparse_output=False),
                categorical,
            ),
        ],
        verbose_feature_names_out=False,
    )


def build_pipeline(model, features: list[str] | None = None) -> Pipeline:
    """Join preprocessing and a model, so both are fitted on training rows only."""
    return Pipeline([("preprocess", build_preprocessor(features)), ("model", model)])
