"""Load, validate and split the customer data.

Run from the project root:  python -m src.data
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


class DataValidationError(ValueError):
    """Raised when the data breaks one or more of our rules."""


def load_raw_data(path: Path = config.RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV, with a helpful error if it is missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Place the CSV in data/raw/.")
    return pd.read_csv(path)


def validate_data(df: pd.DataFrame) -> None:
    """Check the data and report every problem found, not just the first."""
    expected = [
        config.ID_COLUMN,
        *config.NUMERIC_COLUMNS,
        *config.ALLOWED_CATEGORIES,
        config.TARGET,
    ]
    missing_columns = [column for column in expected if column not in df.columns]
    if missing_columns:
        # The remaining checks need these columns, so stop here.
        raise DataValidationError(f"Missing columns: {missing_columns}")
    if df.empty:
        raise DataValidationError("The dataset has no rows.")

    problems = []

    null_counts = df[expected].isna().sum()
    null_counts = null_counts[null_counts > 0]
    if not null_counts.empty:
        problems.append(f"Missing values: {null_counts.to_dict()}")

    duplicate_ids = int(df[config.ID_COLUMN].duplicated().sum())
    if duplicate_ids:
        problems.append(f"{duplicate_ids} duplicate {config.ID_COLUMN} value(s)")

    for column in config.NUMERIC_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[column]):
            problems.append(f"{column} should be numeric but is {df[column].dtype}")
        elif (df[column] < 0).any():
            problems.append(f"{column} contains negative values")

    allowed_values = {**config.ALLOWED_CATEGORIES, config.TARGET: set(config.TARGET_MAP)}
    for column, allowed in allowed_values.items():
        unexpected = set(df[column].dropna().unique()) - allowed
        if unexpected:
            problems.append(f"{column} has unexpected values: {sorted(map(str, unexpected))}")

    if problems:
        raise DataValidationError("Data validation failed:\n- " + "\n- ".join(problems))


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert the target to 0/1 and return (train, test).

    stratify keeps the churn rate the same in both parts.
    """
    df = df.copy()  # never change the caller's DataFrame
    df[config.TARGET] = df[config.TARGET].map(config.TARGET_MAP)
    train, test = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        stratify=df[config.TARGET],
        random_state=config.RANDOM_STATE,
    )
    return train, test


def main() -> None:
    df = load_raw_data()
    print(f"Loaded {len(df):,} rows and {df.shape[1]} columns")

    validate_data(df)
    print("Validation passed")

    train, test = split_data(df)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(config.TRAIN_PATH, index=False)
    test.to_csv(config.TEST_PATH, index=False)

    for name, part in (("Train", train), ("Test", test)):
        print(f"{name}: {len(part):,} rows, churn rate {part[config.TARGET].mean():.2%}")
    print(f"Saved to {config.PROCESSED_DIR}")


if __name__ == "__main__":
    main()
