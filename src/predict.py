"""Score new customers with the saved model and explain each result.

Example:
    predictor = ChurnPredictor.load()
    results = predictor.predict(customers)   # customers is a DataFrame
"""

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from src import config

NUMERIC_INPUTS = [c for c in config.FINAL_FEATURES if c in config.NUMERIC_COLUMNS]
CATEGORICAL_INPUTS = [c for c in config.FINAL_FEATURES if c in config.ALLOWED_CATEGORIES]
RESULT_COLUMNS = ["Churn_Risk", "Contact", "Main_Reasons"]

# Smaller effects than this are not worth showing as a reason.
MIN_REASON_EFFECT = 0.1


class InputError(ValueError):
    """The customer data can't be scored. The message is safe to show to users."""


class ModelNotReadyError(RuntimeError):
    """The saved model is missing or doesn't match the installed libraries."""


def _row_list(mask: pd.Series, limit: int = 5) -> str:
    """Describe where problems are, counting the first customer as row 1."""
    rows = [str(i + 1) for i in np.flatnonzero(mask.to_numpy())]
    extra = f" and {len(rows) - limit} more" if len(rows) > limit else ""
    return f"row {rows[0]}" if len(rows) == 1 else f"rows {', '.join(rows[:limit])}{extra}"


def clean_input(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model's columns with correct types, or raise InputError.

    Every problem is reported at once. Bad rows are never dropped or filled in silently.
    """
    missing = [c for c in config.FINAL_FEATURES if c not in df.columns]
    if missing:
        raise InputError(f"Missing columns: {', '.join(missing)}")
    if df.empty:
        raise InputError("There are no customers to score.")

    clean, problems = pd.DataFrame(index=df.index), []

    for column in NUMERIC_INPUTS:
        blank = df[column].isna()
        values = pd.to_numeric(df[column], errors="coerce").astype(float)
        not_a_number = (values.isna() | np.isinf(values)) & ~blank
        negative = (values < 0) & ~not_a_number
        for mask, problem in (
            (blank, "is empty"), (not_a_number, "is not a number"), (negative, "is negative"),
        ):
            if mask.any():
                problems.append(f"{column} {problem} in {_row_list(mask)}")
        clean[column] = values

    for column in CATEGORICAL_INPUTS:
        # Accept harmless differences such as " yes" and "YES".
        spelling = {value.lower(): value for value in config.ALLOWED_CATEGORIES[column]}
        values = df[column].map(lambda v: spelling.get(str(v).strip().lower()))
        if values.isna().any():
            allowed = " or ".join(sorted(spelling.values(), reverse=True))
            problems.append(f"{column} must be {allowed} in {_row_list(values.isna())}")
        clean[column] = values

    if problems:
        raise InputError("\n".join(problems))
    return clean


@dataclass
class ChurnPredictor:
    """The saved model plus the information needed to use and explain it."""

    model: Pipeline
    metadata: dict

    @classmethod
    def load(
        cls, model_path: Path = config.MODEL_PATH, metadata_path: Path = config.METADATA_PATH
    ) -> "ChurnPredictor":
        """Load the model. Only ever load joblib files you trust: they can run code."""
        for path in (model_path, metadata_path):
            if not Path(path).exists():
                raise ModelNotReadyError(f"{Path(path).name} not found. Run: python -m src.train")
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        # Check before loading: a model saved by another version may fail or misbehave.
        trained_with = metadata.get("scikit_learn_version")
        if trained_with != sklearn.__version__:
            raise ModelNotReadyError(
                f"The model was saved with scikit-learn {trained_with}, but {sklearn.__version__} "
                "is installed. Install requirements.txt or run: python -m src.train"
            )
        if "average_model_inputs" not in metadata:
            raise ModelNotReadyError("The model information is outdated. Run: python -m src.train")
        return cls(joblib.load(model_path), metadata)

    def effects(self, clean: pd.DataFrame) -> pd.DataFrame:
        """How much each input moves a customer away from the average customer.

        Logistic Regression adds up coefficient x input, so each part can be read directly.
        Positive raises churn risk, negative lowers it. The unit is log-odds.
        """
        preprocess = self.model.named_steps["preprocess"]
        names = preprocess.get_feature_names_out()
        average = np.array([self.metadata["average_model_inputs"][name] for name in names])
        coefficients = self.model.named_steps["model"].coef_[0]
        effects = (preprocess.transform(clean) - average) * coefficients
        # "Auto_Renewal_Yes" goes back to its original column name.
        columns = [
            next(c for c in config.FINAL_FEATURES if name == c or name.startswith(f"{c}_"))
            for name in names
        ]
        return pd.DataFrame(effects, columns=columns, index=clean.index)

    def describe(self, column: str, value) -> str:
        """Put one input in plain words, compared with the training average."""
        if column == "Auto_Renewal":
            return f"Auto-renewal is {'on' if value == 'Yes' else 'off'}"
        average = self.metadata["training_averages"][column]
        return f"{column.replace('_', ' ').capitalize()}: {value:g} (average {average:.1f})"

    def main_reasons(self, clean: pd.DataFrame, risky: np.ndarray) -> list[str]:
        """For each customer, up to three inputs behind their high or low risk."""
        effects = self.effects(clean)
        # For low-risk customers, flip the signs so the strongest protection ranks first.
        strength = effects.to_numpy() * np.where(risky, 1, -1)[:, None]
        strongest = np.argsort(-strength, axis=1, kind="stable")[:, :3]
        # Working on whole columns and arrays is far faster than looping over DataFrame rows.
        texts = [[self.describe(column, v) for v in clean[column]] for column in effects.columns]
        return [
            "; ".join(texts[k][row] for k in top if strength[row, k] >= MIN_REASON_EFFECT)
            or "Close to the average customer"
            for row, top in enumerate(strongest)
        ]

    def predict(self, df: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
        """Return df with Churn_Risk, Contact and Main_Reasons, riskiest customer first."""
        threshold = self.metadata["threshold"] if threshold is None else threshold
        if not 0 < threshold < 1:
            raise ValueError("threshold must be between 0 and 1")

        # A fresh index keeps rows aligned even if the caller's index has repeats.
        original = df.reset_index(drop=True)
        clean = clean_input(original)
        risk = self.model.predict_proba(clean)[:, 1]

        results = original.drop(columns=RESULT_COLUMNS, errors="ignore")
        results["Churn_Risk"] = risk
        results["Contact"] = np.where(risk >= threshold, "Yes", "No")
        results["Main_Reasons"] = self.main_reasons(clean, risk >= threshold)
        return results.sort_values("Churn_Risk", ascending=False, kind="stable", ignore_index=True)

    def unusual_values(self, df: pd.DataFrame) -> list[str]:
        """Values outside what the model saw in training, where it is less reliable."""
        clean, warnings = clean_input(df), []
        for column, (low, high) in self.metadata["training_ranges"].items():
            outside = (clean[column] < low) | (clean[column] > high)
            if outside.any():
                warnings.append(
                    f"{column}: {int(outside.sum())} customer(s) outside the range "
                    f"seen in training ({low:g} to {high:g})"
                )
        return warnings
