# Model card: customer churn risk

A short, honest record of what the model does, how good it is and where it should not be used.

## Summary

| | |
|---|---|
| **Type** | Logistic Regression (scikit-learn 1.10.0) |
| **Output** | Estimated probability that a customer churns, from 0 to 1 |
| **Inputs** | Tenure, watch hours, days inactive, content engagement, payment failures, support tickets, auto-renewal |
| **Trained on** | 8,000 synthetic customers, 34.4% churned |
| **Threshold** | 0.333: contact the customer at or above this risk |

## Intended use

- **Suitable for:** learning, demonstration, and discussing how a churn model is built and judged.
- **Not suitable for:** decisions about real customers. It has never seen real data.

## Performance

| Metric | Cross-validation (training customers) | Final test (2,000 unseen customers) |
|---|---|---|
| ROC-AUC | 0.705 | 0.703 (95% interval 0.679 to 0.725) |
| PR-AUC | 0.564 | 0.555 |
| Recall at 0.333 | 0.643 | 0.645 |
| Precision at 0.333 | 0.491 | 0.489 |

On the test set the model caught 444 of 688 churners and flagged 464 customers who stayed.

![Predicted risk compared with actual churn](../reports/figures/08_calibration.png)

In cross-validation, predicted risks were close to actual churn rates.

## How the threshold was chosen

Contacting a customer is worthwhile when `risk > contact cost / (contact cost + missed cost)`. We **assume** a missed
churner costs twice as much as an unneeded contact, which gives 1/3. A real company must supply its own figures.

## Fairness

- Gender, age, region and plan are **not** inputs. Removing them did not lower the score.
- Leaving a column out doesn't guarantee fair results, because other columns could act as stand-ins.
  Performance was **not** compared between groups.

## Risks and limitations

1. **Synthetic data.** Patterns may not exist in real life.
2. **Possible leakage in time.** Inactivity may have been recorded after cancellation. Without it,
   cross-validated ROC-AUC is 0.668.
3. **Association, not cause.** "Inactivity raises risk" does not mean that reducing inactivity prevents churn.
4. **Unusual values.** Inputs outside the training range get a warning, because the model is less reliable there.
5. **No monitoring.** Real customer behaviour changes, so a live model would need regular checks and retraining.

## Explanations

Each reason is an input's exact contribution to the score, compared with the average training customer.
It explains **the model**, not the customer's true motives.
