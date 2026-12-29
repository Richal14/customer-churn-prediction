"""Score the baselines, then train and save the final model.

Run from the project root:  python -m src.train

Only the training file is used. src/evaluate.py handles the test file.
"""

import json

import joblib
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_validate
from sklearn.pipeline import Pipeline

from src import config
from src.evaluate import best_threshold
from src.features import build_pipeline, split_features_target

SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "accuracy": "accuracy",
    # The dummy model never predicts churn, so its precision is 0/0. Count that as 0.
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
}


def get_baseline_models() -> dict:
    """The simplest possible guess, and a simple real model."""
    return {
        "Dummy (always 'stays')": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000),
    }


def make_folds() -> StratifiedKFold:
    """The same folds for every model, so the comparison is fair."""
    return StratifiedKFold(
        n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )


def cross_validate_models(models: dict, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Return the mean and standard deviation of each metric across the folds."""
    rows = {}
    for name, model in models.items():
        scores = cross_validate(build_pipeline(model), X, y, cv=make_folds(), scoring=SCORING)
        row = {}
        for metric in SCORING:
            row[f"{metric}_mean"] = scores[f"test_{metric}"].mean()
            row[f"{metric}_std"] = scores[f"test_{metric}"].std(ddof=1)
        rows[name] = row
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("model")


def build_final_model() -> Pipeline:
    """The model chosen in Milestone 4, not yet fitted."""
    return build_pipeline(LogisticRegression(max_iter=1000), config.FINAL_FEATURES)


def train_final_model(train: pd.DataFrame) -> tuple[Pipeline, dict]:
    """Fit on all training customers. Return the model and a record of how it was made."""
    X, y = train[config.FINAL_FEATURES], train[config.TARGET]
    cv_scores = cross_val_score(build_final_model(), X, y, cv=make_folds(), scoring="roc_auc")
    model = build_final_model().fit(X, y)
    preprocess = model.named_steps["preprocess"]
    numeric = [c for c in config.FINAL_FEATURES if c in config.NUMERIC_COLUMNS]
    metadata = {
        "model": "LogisticRegression",
        "features": config.FINAL_FEATURES,
        "threshold": best_threshold(config.MISSED_CHURNER_COST, config.UNNEEDED_CONTACT_COST),
        "missed_churner_cost": config.MISSED_CHURNER_COST,
        "unneeded_contact_cost": config.UNNEEDED_CONTACT_COST,
        "cv_roc_auc": float(cv_scores.mean()),
        "training_customers": len(train),
        "scikit_learn_version": sklearn.__version__,
        "data": "synthetic",
        # Used by src/predict.py to explain predictions and spot unusual values.
        "training_averages": {c: float(X[c].mean()) for c in numeric},
        "training_ranges": {c: [float(X[c].min()), float(X[c].max())] for c in numeric},
        "average_model_inputs": dict(
            zip(preprocess.get_feature_names_out(), preprocess.transform(X).mean(axis=0).tolist())
        ),
    }
    return model, metadata


def main() -> None:
    if not config.TRAIN_PATH.exists():
        raise SystemExit("Training data not found. Run this first: python -m src.data")

    train = pd.read_csv(config.TRAIN_PATH)
    X, y = split_features_target(train)
    print(f"{config.CV_FOLDS}-fold cross-validation on {len(X):,} training customers\n")

    results = cross_validate_models(get_baseline_models(), X, y)
    for name, row in results.iterrows():
        print(name)
        for metric in SCORING:
            print(f"  {metric:<10} {row[f'{metric}_mean']:.3f} (+/- {row[f'{metric}_std']:.3f})")

    path = config.PROJECT_ROOT / "reports" / "baseline_cv.csv"
    results.round(4).to_csv(path)
    print(f"\nSaved to {path}")

    model, metadata = train_final_model(train)
    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.MODEL_PATH)
    config.METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        f"\nFinal model: Logistic Regression on {len(config.FINAL_FEATURES)} behaviour columns\n"
        f"  roc_auc    {metadata['cv_roc_auc']:.3f} in cross-validation\n"
        f"  threshold  {metadata['threshold']:.3f}\n"
        f"Saved to {config.MODEL_PATH}"
    )


if __name__ == "__main__":
    main()
