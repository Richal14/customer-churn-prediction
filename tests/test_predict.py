"""Tests for scoring and explaining new customers."""

import json

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data import load_raw_data, split_data
from src.predict import ChurnPredictor, InputError, ModelNotReadyError, clean_input
from src.train import train_final_model


@pytest.fixture(scope="module")
def predictor() -> ChurnPredictor:
    train, _ = split_data(load_raw_data())
    return ChurnPredictor(*train_final_model(train))


@pytest.fixture
def customers() -> pd.DataFrame:
    """A low-risk, an average and a high-risk customer, in that order."""
    return pd.DataFrame(
        {
            "Customer_ID": ["low", "average", "high"],
            "Tenure_Months": [60, 36, 4],
            "Watch_Hours": [30.0, 18.0, 4.0],
            "Days_Inactive": [0, 11, 35],
            "Content_Engagement": [80, 36, 10],
            "Payment_Failures": [0, 0, 2],
            "Support_Tickets": [0, 1, 4],
            "Auto_Renewal": ["Yes", "Yes", "No"],
        }
    )


def test_results_are_ranked_and_keep_customer_ids(predictor, customers):
    results = predictor.predict(customers)
    assert list(results["Customer_ID"]) == ["high", "average", "low"]
    assert results["Churn_Risk"].between(0, 1).all()
    assert results.iloc[0]["Contact"] == "Yes"
    assert results.iloc[-1]["Contact"] == "No"


def test_batch_and_single_scores_match(predictor, customers):
    batch = predictor.predict(customers).set_index("Customer_ID")["Churn_Risk"]
    for i in range(len(customers)):
        single = predictor.predict(customers.iloc[[i]]).iloc[0]
        assert single["Churn_Risk"] == pytest.approx(batch[single["Customer_ID"]])


def test_repeated_index_does_not_mix_up_customers(predictor, customers):
    customers.index = [0, 0, 0]
    assert list(predictor.predict(customers)["Customer_ID"]) == ["high", "average", "low"]


def test_input_is_not_modified(predictor, customers):
    before = customers.copy()
    predictor.predict(customers)
    pd.testing.assert_frame_equal(customers, before)


def test_threshold_controls_contact(predictor, customers):
    assert (predictor.predict(customers, threshold=0.01)["Contact"] == "Yes").all()
    assert (predictor.predict(customers, threshold=0.99)["Contact"] == "No").all()
    with pytest.raises(ValueError, match="between 0 and 1"):
        predictor.predict(customers, threshold=1.5)


def test_effects_add_up_to_the_prediction(predictor, customers):
    """The explanation must match the model exactly, not just look plausible."""
    clean = clean_input(customers)
    model = predictor.model.named_steps["model"]
    average = np.array(list(predictor.metadata["average_model_inputs"].values()))
    average_score = model.intercept_[0] + average @ model.coef_[0]
    log_odds = average_score + predictor.effects(clean).sum(axis=1)
    expected = predictor.model.predict_proba(clean)[:, 1]
    assert np.allclose(1 / (1 + np.exp(-log_odds)), expected)


def test_reasons_name_the_real_drivers(predictor, customers):
    results = predictor.predict(customers).set_index("Customer_ID")["Main_Reasons"]
    assert "Days inactive: 35" in results["high"]
    assert "Payment failures: 2" in results["high"]
    assert "Content engagement: 80" in results["low"]


def test_missing_column_is_named(customers):
    with pytest.raises(InputError, match="Missing columns: Days_Inactive"):
        clean_input(customers.drop(columns="Days_Inactive"))


def test_no_customers_is_rejected(customers):
    with pytest.raises(InputError, match="no customers"):
        clean_input(customers.head(0))


def test_every_problem_is_reported_with_its_row(customers):
    bad = customers.astype(object)
    bad.loc[0, "Tenure_Months"] = None
    bad.loc[1, "Watch_Hours"] = "lots"
    bad.loc[2, "Days_Inactive"] = -3
    bad.loc[1, "Auto_Renewal"] = "Maybe"
    with pytest.raises(InputError) as error:
        clean_input(bad)
    message = str(error.value)
    assert "Tenure_Months is empty in row 1" in message
    assert "Watch_Hours is not a number in row 2" in message
    assert "Days_Inactive is negative in row 3" in message
    assert "Auto_Renewal must be Yes or No in row 2" in message


def test_infinity_is_rejected(customers):
    customers["Watch_Hours"] = [1.0, np.inf, 2.0]
    with pytest.raises(InputError, match="not a number in row 2"):
        clean_input(customers)


def test_harmless_formatting_is_accepted(customers):
    customers["Auto_Renewal"] = [" yes", "YES", "no "]
    customers["Tenure_Months"] = ["60", "36", "4"]
    clean = clean_input(customers)
    assert list(clean["Auto_Renewal"]) == ["Yes", "Yes", "No"]
    assert list(clean["Tenure_Months"]) == [60, 36, 4]


def test_unusual_values_are_flagged(predictor, customers):
    assert predictor.unusual_values(customers) == []
    customers.loc[0, "Days_Inactive"] = 300
    assert "Days_Inactive: 1 customer(s)" in predictor.unusual_values(customers)[0]


def test_missing_model_says_what_to_run(tmp_path):
    with pytest.raises(ModelNotReadyError, match="src.train"):
        ChurnPredictor.load(tmp_path / "none.joblib", config.METADATA_PATH)


def test_wrong_library_version_is_caught_before_loading(tmp_path):
    model, metadata = tmp_path / "model.joblib", tmp_path / "metadata.json"
    model.write_bytes(b"not a real model")  # would crash if it were loaded
    metadata.write_text(json.dumps({"scikit_learn_version": "0.1"}))
    with pytest.raises(ModelNotReadyError, match="0.1"):
        ChurnPredictor.load(model, metadata)
