"""Cost-based threshold, metrics, and the final test.

Run from the project root, after python -m src.train:  python -m src.evaluate

The test set gives an honest score only if no decision is changed because of it.
"""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from src import config


def best_threshold(missed_cost: float, contact_cost: float) -> float:
    """Probability above which contacting a customer is cheaper than not contacting.

    Not contacting costs p * missed_cost on average, contacting costs (1 - p) * contact_cost.
    They are equal at p = contact_cost / (contact_cost + missed_cost).
    This only holds if the probabilities are well calibrated.
    """
    if missed_cost <= 0 or contact_cost <= 0:
        raise ValueError("Costs must be greater than zero.")
    return contact_cost / (contact_cost + missed_cost)


def cost_per_1000(y, flagged, missed_cost: float, contact_cost: float) -> float:
    """Average cost of the mistakes for every 1,000 customers."""
    y, flagged = np.asarray(y), np.asarray(flagged, dtype=bool)
    missed = ((y == 1) & ~flagged).sum()
    unneeded = ((y == 0) & flagged).sum()
    return float(1000 * (missed * missed_cost + unneeded * contact_cost) / len(y))


def evaluate_predictions(y, probability, threshold: float) -> dict:
    """All metrics for one set of predictions."""
    y, probability = np.asarray(y), np.asarray(probability)
    flagged = probability >= threshold
    tn, fp, fn, tp = (int(n) for n in confusion_matrix(y, flagged, labels=[0, 1]).ravel())
    costs = (config.MISSED_CHURNER_COST, config.UNNEEDED_CONTACT_COST)
    return {
        "roc_auc": float(roc_auc_score(y, probability)),
        "pr_auc": float(average_precision_score(y, probability)),
        "accuracy": (tp + tn) / len(y),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "share_flagged": (tp + fp) / len(y),
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "cost_per_1000": cost_per_1000(y, flagged, *costs),
        "cost_per_1000_contact_nobody": cost_per_1000(y, np.zeros(len(y)), *costs),
        "cost_per_1000_contact_everybody": cost_per_1000(y, np.ones(len(y)), *costs),
    }


def threshold_table(y, probability, ratios=(1, 2, 3, 5)) -> pd.DataFrame:
    """Show how the threshold and its results change with the cost assumption."""
    rows = []
    for ratio in ratios:
        threshold = best_threshold(ratio, 1)
        result = evaluate_predictions(y, probability, threshold)
        flagged = np.asarray(probability) >= threshold
        rows.append(
            {
                "missed_vs_unneeded_cost": f"{ratio}:1",
                "threshold": threshold,
                "share_flagged": result["share_flagged"],
                "precision": result["precision"],
                "recall": result["recall"],
                "model_cost": cost_per_1000(y, flagged, ratio, 1),
                "contact_nobody_cost": cost_per_1000(y, np.zeros(len(y)), ratio, 1),
                "contact_everybody_cost": cost_per_1000(y, np.ones(len(y)), ratio, 1),
            }
        )
    return pd.DataFrame(rows).set_index("missed_vs_unneeded_cost")


def top_risk_table(y, probability, shares=(0.1, 0.2, 0.3)) -> pd.DataFrame:
    """If the team can only contact the riskiest X%, how many are churners?"""
    ordered = pd.Series(np.asarray(y)).iloc[np.argsort(-np.asarray(probability), kind="stable")]
    rows = []
    for share in shares:
        top = ordered.head(int(round(share * len(ordered))))
        rows.append(
            {
                "contacted": f"Riskiest {share:.0%}",
                "customers": len(top),
                "precision": float(top.mean()),
                "recall": float(top.sum() / ordered.sum()),
            }
        )
    return pd.DataFrame(rows).set_index("contacted")


def bootstrap_auc_interval(y, probability, repeats: int = 1000) -> tuple[float, float]:
    """95% interval for ROC-AUC: re-draw the customers many times and re-score."""
    y, probability = np.asarray(y), np.asarray(probability)
    rng = np.random.default_rng(config.RANDOM_STATE)
    scores = []
    while len(scores) < repeats:
        rows = rng.integers(0, len(y), len(y))
        if y[rows].min() != y[rows].max():  # ROC-AUC needs both classes
            scores.append(roc_auc_score(y[rows], probability[rows]))
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def main() -> None:
    for path, command in ((config.TEST_PATH, "src.data"), (config.MODEL_PATH, "src.train")):
        if not path.exists():
            raise SystemExit(f"{path.name} not found. Run this first: python -m {command}")

    model = joblib.load(config.MODEL_PATH)
    metadata = json.loads(config.METADATA_PATH.read_text(encoding="utf-8"))
    test = pd.read_csv(config.TEST_PATH)
    y = test[config.TARGET]
    probability = model.predict_proba(test)[:, 1]

    results = evaluate_predictions(y, probability, metadata["threshold"])
    results["roc_auc_95_interval"] = bootstrap_auc_interval(y, probability)
    results["customers"] = len(test)
    results["threshold"] = metadata["threshold"]
    results["top_risk"] = top_risk_table(y, probability).reset_index().to_dict("records")
    config.TEST_RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    low, high = results["roc_auc_95_interval"]
    print(f"Final test on {len(test):,} unseen customers (threshold {metadata['threshold']:.3f})\n")
    print(f"  ROC-AUC    {results['roc_auc']:.3f}  (95% interval {low:.3f} to {high:.3f})")
    print(f"             cross-validation said {metadata['cv_roc_auc']:.3f}")
    for metric in ("pr_auc", "accuracy", "precision", "recall", "share_flagged"):
        print(f"  {metric:<13} {results[metric]:.3f}")
    print("\nCost of mistakes per 1,000 customers (in units of one unneeded contact)")
    print(f"  Contact nobody     {results['cost_per_1000_contact_nobody']:.0f}")
    print(f"  Contact everybody  {results['cost_per_1000_contact_everybody']:.0f}")
    print(f"  Use the model      {results['cost_per_1000']:.0f}")
    print(f"\nSaved to {config.TEST_RESULTS_PATH}")


if __name__ == "__main__":
    main()
