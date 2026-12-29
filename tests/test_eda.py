"""Tests for the SQL and statistics helpers."""

import pandas as pd
import pytest

from src import config
from src.data import load_raw_data, split_data
from src.eda import (
    churn_rate_table,
    compare_categorical_columns,
    compare_numeric_columns,
    load_queries,
    run_query,
)


@pytest.fixture(scope="module")
def train() -> pd.DataFrame:
    return split_data(load_raw_data())[0]


@pytest.mark.parametrize("name", load_queries())
def test_every_query_runs(train, name):
    assert not run_query(train, load_queries()[name]).empty


@pytest.mark.parametrize(
    "name", ["by_plan", "by_inactivity", "by_engagement", "payment_and_renewal", "warning_signs"]
)
def test_grouped_queries_count_every_customer(train, name):
    result = run_query(train, load_queries()[name])
    assert result["customers"].sum() == len(train)


def test_sql_and_pandas_agree(train):
    sql = run_query(train, load_queries()["by_plan"]).set_index("Subscription_Type")
    pandas = churn_rate_table(train, "Subscription_Type")
    for plan in pandas.index:
        assert sql.loc[plan, "customers"] == pandas.loc[plan, "customers"]
        # SQL rounds to 1 decimal place, so allow half of that.
        assert sql.loc[plan, "churn_pct"] == pytest.approx(
            100 * pandas.loc[plan, "churn_rate"], abs=0.0501
        )


def test_confidence_interval_contains_rate(train):
    table = churn_rate_table(train, "Region")
    assert (table["ci_low"] < table["churn_rate"]).all()
    assert (table["churn_rate"] < table["ci_high"]).all()


def test_effects_are_right_for_known_relationships(train):
    df = train.copy()
    df["Age"] = 20 + 30 * df[config.TARGET]  # every churned customer is older
    df["Tenure_Months"] = 50 - 30 * df[config.TARGET]  # every churned customer is newer
    df["Watch_Hours"] = 10.0  # no difference at all
    df["Auto_Renewal"] = df[config.TARGET].map({1: "No", 0: "Yes"})  # perfect match

    numeric = compare_numeric_columns(df, n_tests=15).set_index("column")
    categorical = compare_categorical_columns(df, n_tests=15).set_index("column")

    assert numeric.loc["Age", "effect"] == pytest.approx(1)
    assert numeric.loc["Tenure_Months", "effect"] == pytest.approx(-1)
    assert numeric.loc["Watch_Hours", "effect"] == pytest.approx(0)
    assert not numeric.loc["Watch_Hours", "significant"]
    assert categorical.loc["Auto_Renewal", "effect"] == pytest.approx(1)
