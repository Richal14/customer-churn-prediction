"""Tests for preprocessing and the baseline models."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src import config
from src.data import load_raw_data, split_data
from src.features import build_pipeline, build_preprocessor, split_features_target
from src.train import cross_validate_models, get_baseline_models


@pytest.fixture(scope="module")
def train() -> pd.DataFrame:
    return split_data(load_raw_data())[0]


def test_answer_id_and_repeats_are_not_inputs(train):
    X, y = split_features_target(train)
    forbidden = {config.TARGET, config.ID_COLUMN, *config.REDUNDANT_COLUMNS}
    assert forbidden.isdisjoint(X.columns)
    assert y.name == config.TARGET


def test_preprocessor_output_is_scaled_and_complete(train):
    X, _ = split_features_target(train)
    output = build_preprocessor().set_output(transform="pandas").fit_transform(X)
    numeric = output[config.NUMERIC_FEATURES]

    assert len(output) == len(X)
    assert not output.isna().any().any()
    assert np.allclose(numeric.mean(), 0)
    assert np.allclose(numeric.std(ddof=0), 1)


def test_scaler_learns_from_fitted_rows_only(train):
    """The leakage guard: predicting on new rows must not change what was learned."""
    X, y = split_features_target(train)
    first, rest = X.iloc[:1000], X.iloc[1000:]
    pipeline = build_pipeline(LogisticRegression(max_iter=1000)).fit(first, y.iloc[:1000])
    pipeline.predict(rest)

    scaler = pipeline.named_steps["preprocess"].named_transformers_["numeric"]
    assert np.allclose(scaler.mean_, first[config.NUMERIC_FEATURES].mean())
    assert not np.allclose(scaler.mean_, X[config.NUMERIC_FEATURES].mean())


def test_unknown_category_is_rejected(train):
    X, y = split_features_target(train)
    pipeline = build_pipeline(LogisticRegression(max_iter=1000)).fit(X, y)
    stranger = X.head(1).assign(Region="Atlantis")
    with pytest.raises(ValueError, match="unknown categories"):
        pipeline.predict(stranger)


def test_logistic_regression_beats_dummy(train):
    X, y = split_features_target(train)
    results = cross_validate_models(get_baseline_models(), X, y)
    dummy, logistic = results.iloc[0], results.iloc[1]

    assert dummy["roc_auc_mean"] == pytest.approx(0.5)
    assert dummy["recall_mean"] == 0
    assert logistic["roc_auc_mean"] > 0.65
