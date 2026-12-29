"""Tests for the threshold, the cost calculation and the final model."""

import numpy as np
import pytest

from src import config
from src.data import load_raw_data, split_data
from src.evaluate import (
    best_threshold,
    bootstrap_auc_interval,
    cost_per_1000,
    evaluate_predictions,
    top_risk_table,
)
from src.train import train_final_model


@pytest.fixture(scope="module")
def final_model():
    """Train on the training split only. These tests never score the test split."""
    train, _ = split_data(load_raw_data())
    model, metadata = train_final_model(train)
    return model, metadata, train


@pytest.mark.parametrize("missed, contact, expected", [(1, 1, 1 / 2), (2, 1, 1 / 3), (4, 1, 1 / 5)])
def test_threshold_formula(missed, contact, expected):
    assert best_threshold(missed, contact) == pytest.approx(expected)


def test_threshold_rejects_impossible_costs():
    with pytest.raises(ValueError, match="greater than zero"):
        best_threshold(0, 1)


def test_cost_counts_each_mistake_once():
    y = [1, 1, 0, 0]
    flagged = [True, False, True, False]  # one missed churner, one unneeded contact
    assert cost_per_1000(y, flagged, missed_cost=2, contact_cost=1) == 1000 * (2 + 1) / 4


def test_metrics_on_a_small_known_case():
    result = evaluate_predictions([1, 1, 0, 0], [0.9, 0.2, 0.6, 0.1], threshold=0.5)
    assert (result["precision"], result["recall"], result["accuracy"]) == (0.5, 0.5, 0.5)
    assert result["roc_auc"] == 0.75


def test_nobody_flagged_does_not_crash():
    result = evaluate_predictions([1, 0], [0.2, 0.1], threshold=0.9)
    assert result["precision"] == 0.0


def test_top_risk_picks_the_highest_probabilities():
    y = [0] * 8 + [1, 1]
    probability = np.linspace(0, 1, 10)
    assert top_risk_table(y, probability, shares=(0.2,)).iloc[0]["precision"] == 1.0


def test_bootstrap_interval_is_ordered():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    low, high = bootstrap_auc_interval(y, y * 0.3 + rng.random(200), repeats=100)
    assert 0 <= low < high <= 1


def test_final_model_ignores_sensitive_and_extra_columns(final_model):
    model, _, train = final_model
    changed = train.head(50).assign(Gender="Male", Region="North", Age=99)
    assert np.allclose(
        model.predict_proba(train.head(50)), model.predict_proba(changed)
    )


def test_final_model_reacts_in_the_expected_direction(final_model):
    model, _, train = final_model
    customer = train.head(1)

    def risk(df):
        return model.predict_proba(df)[0, 1]

    assert risk(customer.assign(Days_Inactive=40)) > risk(customer.assign(Days_Inactive=0))
    assert risk(customer.assign(Auto_Renewal="No")) > risk(customer.assign(Auto_Renewal="Yes"))


def test_metadata_matches_config(final_model):
    _, metadata, _ = final_model
    assert metadata["features"] == config.FINAL_FEATURES
    assert metadata["threshold"] == pytest.approx(1 / 3)
    assert metadata["cv_roc_auc"] > 0.65
