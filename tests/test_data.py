"""Tests for loading, validating and splitting the data."""

import pandas as pd
import pytest

from src import config
from src.data import DataValidationError, load_raw_data, split_data, validate_data


@pytest.fixture
def df() -> pd.DataFrame:
    """Give each test a fresh copy of the real dataset."""
    return load_raw_data()


def test_real_dataset_is_valid(df):
    validate_data(df)  # passes if no error is raised


def test_missing_file_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="data/raw"):
        load_raw_data(tmp_path / "nope.csv")


def test_missing_column_is_rejected(df):
    with pytest.raises(DataValidationError, match="Watch_Hours"):
        validate_data(df.drop(columns="Watch_Hours"))


def test_empty_dataset_is_rejected(df):
    with pytest.raises(DataValidationError, match="no rows"):
        validate_data(df.head(0))


def test_wrong_type_is_rejected(df):
    df["Age"] = "unknown"
    with pytest.raises(DataValidationError, match="Age should be numeric"):
        validate_data(df)


def test_all_problems_are_reported_together(df):
    df.loc[0, "Age"] = -5
    df.loc[1, "Region"] = "Atlantis"
    df.loc[2, "Watch_Hours"] = None
    df.loc[3, "Customer_ID"] = df.loc[4, "Customer_ID"]

    with pytest.raises(DataValidationError) as error:
        validate_data(df)

    message = str(error.value)
    for expected in ("Age", "Atlantis", "Watch_Hours", "duplicate"):
        assert expected in message


def test_split_has_no_shared_or_lost_customers(df):
    train, test = split_data(df)
    train_ids, test_ids = set(train[config.ID_COLUMN]), set(test[config.ID_COLUMN])

    assert train_ids.isdisjoint(test_ids)
    assert train_ids | test_ids == set(df[config.ID_COLUMN])
    assert len(test) == round(len(df) * config.TEST_SIZE)


def test_split_preserves_churn_rate(df):
    train, test = split_data(df)
    assert set(train[config.TARGET]) == {0, 1}
    assert train[config.TARGET].mean() == pytest.approx(test[config.TARGET].mean(), abs=0.001)


def test_split_is_reproducible(df):
    first_train, first_test = split_data(df)
    second_train, second_test = split_data(df)
    pd.testing.assert_frame_equal(first_train, second_train)
    pd.testing.assert_frame_equal(first_test, second_test)
