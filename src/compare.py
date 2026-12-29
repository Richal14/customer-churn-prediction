"""Compare input columns and tuned models with cross-validation.

Run from the project root:  python -m src.compare

Only the training file is used, so the test set cannot influence any choice.
"""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score

from src import config
from src.features import build_pipeline
from src.train import make_folds

REPORTS = config.PROJECT_ROOT / "reports"

# Columns with no detectable link to churn in Milestone 2.
WEAK_COLUMNS = [
    "Age", "Device_Count", "Profile_Count", "Gender", "Subscription_Type", "Region",
]


def without(columns: list[str]) -> list[str]:
    return [c for c in config.FEATURES if c not in columns]


FEATURE_SETS = {
    "Baseline (13 columns)": config.FEATURES,
    "Baseline + the 2 repeated columns": config.FEATURES + config.REDUNDANT_COLUMNS,
    "Without gender": without(["Gender"]),
    "Behaviour only (7 columns)": without(WEAK_COLUMNS),
    "Behaviour only, without inactivity": without([*WEAK_COLUMNS, "Days_Inactive"]),
}

# Small grids: enough to see whether tuning matters, quick enough to re-run.
CANDIDATES = {
    "Logistic Regression": (
        LogisticRegression(max_iter=1000),
        {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
    ),
    "Random Forest": (
        RandomForestClassifier(n_estimators=200, random_state=config.RANDOM_STATE),
        {"model__min_samples_leaf": [10, 50, 150], "model__max_features": ["sqrt", 0.5]},
    ),
    "Gradient Boosting": (
        HistGradientBoostingClassifier(max_iter=150, random_state=config.RANDOM_STATE),
        {"model__learning_rate": [0.03, 0.1], "model__max_leaf_nodes": [2, 4, 8]},
    ),
}


def compare_feature_sets(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Score Logistic Regression with each set of input columns."""
    rows = []
    for name, features in FEATURE_SETS.items():
        pipeline = build_pipeline(LogisticRegression(max_iter=1000), features)
        scores = cross_val_score(pipeline, X, y, cv=make_folds(), scoring="roc_auc")
        rows.append(
            {"features": name, "roc_auc_mean": scores.mean(), "roc_auc_std": scores.std(ddof=1)}
        )
    return pd.DataFrame(rows).set_index("features")


def tune_models(X: pd.DataFrame, y: pd.Series, features: list[str]) -> pd.DataFrame:
    """Try every setting in each grid and keep the best one per model."""
    rows = []
    for name, (model, grid) in CANDIDATES.items():
        search = GridSearchCV(
            build_pipeline(model, features),
            grid,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
            refit="roc_auc",
            cv=make_folds(),
            n_jobs=4,
            return_train_score=True,
        ).fit(X, y)
        best, cv = search.best_index_, search.cv_results_
        # GridSearchCV divides by n; rescale to n - 1 to match the baseline table.
        sample_std = cv["std_test_roc_auc"][best] * (config.CV_FOLDS / (config.CV_FOLDS - 1)) ** 0.5
        settings = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
        rows.append(
            {
                "model": name,
                "roc_auc_mean": cv["mean_test_roc_auc"][best],
                "roc_auc_std": sample_std,
                "pr_auc_mean": cv["mean_test_pr_auc"][best],
                "train_roc_auc": cv["mean_train_roc_auc"][best],
                "best_settings": settings,
                "settings_tried": len(cv["params"]),
                "worst_setting_roc_auc": cv["mean_test_roc_auc"].min(),
            }
        )
    return pd.DataFrame(rows).set_index("model")


def main() -> None:
    if not config.TRAIN_PATH.exists():
        raise SystemExit("Training data not found. Run this first: python -m src.data")
    train = pd.read_csv(config.TRAIN_PATH)
    X, y = train.drop(columns=config.TARGET), train[config.TARGET]

    print("Step 1: which columns? (Logistic Regression)\n")
    feature_results = compare_feature_sets(X, y)
    print(feature_results.round(4).to_string())
    feature_results.round(4).to_csv(REPORTS / "feature_comparison.csv")

    print("\nStep 2: which model? (behaviour columns only)\n")
    model_results = tune_models(X, y, FEATURE_SETS["Behaviour only (7 columns)"])
    print(model_results.round(4).to_string())
    model_results.round(4).to_csv(REPORTS / "model_comparison.csv")


if __name__ == "__main__":
    main()
