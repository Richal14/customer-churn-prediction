"""Helpers for exploration: run the SQL file and test which columns relate to churn."""

import re
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src import config

SQL_PATH = config.PROJECT_ROOT / "sql" / "churn_queries.sql"


def load_queries(path: Path = SQL_PATH) -> dict[str, str]:
    """Split the SQL file into {name: query} using its '-- name:' lines."""
    text = Path(path).read_text(encoding="utf-8")
    parts = re.split(r"^-- name:\s*(\w+)\s*$", text, flags=re.MULTILINE)
    # parts = [header, name1, query1, name2, query2, ...]
    return {name: query.strip() for name, query in zip(parts[1::2], parts[2::2])}


def run_query(df: pd.DataFrame, query: str) -> pd.DataFrame:
    """Load df into a temporary in-memory database as 'customers' and query it."""
    with closing(sqlite3.connect(":memory:")) as connection:
        df.to_sql("customers", connection, index=False)
        return pd.read_sql_query(query, connection)


def churn_rate_table(df: pd.DataFrame, groups) -> pd.DataFrame:
    """Churn rate per group with a 95% Wilson confidence interval."""
    table = df.groupby(groups, observed=True)[config.TARGET].agg(
        customers="size", churned="sum"
    )
    intervals = [
        stats.binomtest(int(row.churned), int(row.customers)).proportion_ci(method="wilson")
        for row in table.itertuples()
    ]
    table["churn_rate"] = table["churned"] / table["customers"]
    table["ci_low"] = [interval.low for interval in intervals]
    table["ci_high"] = [interval.high for interval in intervals]
    return table


def _add_adjusted_p(results: pd.DataFrame, n_tests: int) -> pd.DataFrame:
    """Bonferroni: multiply p by the number of tests, because more tests mean more flukes."""
    results["p_adjusted"] = (results["p_value"] * n_tests).clip(upper=1.0)
    results["significant"] = results["p_adjusted"] < 0.05
    return results


def compare_numeric_columns(df: pd.DataFrame, n_tests: int) -> pd.DataFrame:
    """Mann-Whitney U test for each numeric column: churned vs stayed.

    effect is the rank-biserial correlation, from -1 to 1. Positive means churned
    customers tend to have higher values, negative means lower, 0 means no difference.
    """
    churned = df[df[config.TARGET] == 1]
    stayed = df[df[config.TARGET] == 0]
    rows = []
    for column in config.NUMERIC_COLUMNS:
        u, p = stats.mannwhitneyu(churned[column], stayed[column], alternative="two-sided")
        rows.append(
            {
                "column": column,
                "mean_churned": churned[column].mean(),
                "mean_stayed": stayed[column].mean(),
                "effect": 2 * u / (len(churned) * len(stayed)) - 1,
                "p_value": p,
            }
        )
    results = _add_adjusted_p(pd.DataFrame(rows), n_tests)
    return results.sort_values("effect", key=np.abs, ascending=False, ignore_index=True)


def compare_categorical_columns(df: pd.DataFrame, n_tests: int) -> pd.DataFrame:
    """Chi-square test for each categorical column against churn.

    effect is Cramer's V, from 0 (no association) to 1 (perfect association).
    """
    rows = []
    for column in config.ALLOWED_CATEGORIES:
        counts = pd.crosstab(df[column], df[config.TARGET])
        chi2, p, _, _ = stats.chi2_contingency(counts, correction=False)
        smaller_side = min(counts.shape) - 1
        effect = np.sqrt(chi2 / (counts.to_numpy().sum() * smaller_side))
        rows.append({"column": column, "effect": effect, "p_value": p})
    results = _add_adjusted_p(pd.DataFrame(rows), n_tests)
    return results.sort_values("effect", ascending=False, ignore_index=True)
