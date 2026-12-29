# Customer Churn Prediction

Predicts which streaming subscribers are likely to cancel, explains why, and suggests who to contact first.

**[Try the live app](https://customer-churn-prediction-ikjd.onrender.com)** (it may take about a minute to wake up)

![Scoring one customer in the app](docs/screenshots/one_customer.png)

> **This project uses synthetic data.** It is inspired by the streaming industry, is not affiliated with Netflix,
> and says nothing about real Netflix customers.

## The problem

Subscription companies lose recurring income when customers cancel. Retention teams can't contact everyone, so
they need to know **who is at risk, why, and when contacting them is worth it**.

## Results

The final model is a Logistic Regression on 7 behaviour columns.

| Final test on 2,000 unseen customers | Result |
|---|---|
| ROC-AUC | **0.703** (95% interval 0.679 to 0.725; guessing is 0.5) |
| PR-AUC | 0.555 (guessing: 0.344) |
| Churners caught (recall) | 65% |
| Flagged customers who really churn (precision) | 49% |
| Accuracy | 64.6% (always guessing "stays": 65.6%) |

Accuracy is slightly below the simplest guess **on purpose**. The threshold accepts more false alarms to miss fewer
churners. It assumes that missing a churner costs twice as much as an unneeded contact. That ratio is my
assumption, not a fact from the data, and the app lets you change it.

### Why such a simple model?

It scored as well as the complex ones and is easier to explain.

| Model | Cross-validated ROC-AUC |
|---|---|
| Dummy (always "stays") | 0.500 |
| Random Forest (tuned) | 0.697 |
| Gradient Boosting (tuned) | 0.702 |
| **Logistic Regression** | **0.705** |

### What is linked to churn?

![Churn by inactivity and engagement](reports/figures/01_activity.png)

- **Inactivity is the strongest signal:** churn is 24% up to a week inactive and 60% beyond three weeks.
- **Payment problems add up:** churn is 26% with auto-renewal on and no payment failures, and 74% with auto-renewal
  off and two or more failures (a small group of 116 customers).
- **Plan, fee and region show no detectable link** with churn.

These are associations, not proof of cause.

## The app

To try the file upload, use [docs/sample_customers.csv](docs/sample_customers.csv), which has seven made-up customers.

![Scoring a customer file](docs/screenshots/customer_file.png)

- Scores one customer or a whole CSV file, with the riskiest customers first
- Gives the main reasons for every prediction
- Shows how the cost assumption changes who gets contacted
- Lists exactly which rows to fix when a file has problems

## How it works

```mermaid
flowchart LR
    A[Raw CSV] --> B[Validate]
    B --> C{Split 80/20}
    C -->|8,000 customers| D[Explore]
    C -->|8,000 customers| E[Compare and tune<br/>5-fold cross-validation]
    D --> E
    E --> F[Final model<br/>and threshold]
    C -->|2,000 customers| G[Final test]
    F --> G
    F --> H[Prediction module]
    H --> I[Streamlit app]
```

The test customers are kept apart until every choice is fixed. More detail: [docs/architecture.md](docs/architecture.md).

## Run it

Tested with Python 3.14 on Windows. The live app runs on Render.

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

**macOS or Linux** (not tested)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

The trained model is included, so the app works straight away.

### Rebuild everything from the raw data

```bash
python -m src.data       # validate and split the data
python -m src.compare    # compare columns and tuned models (about a minute)
python -m src.train      # train and save the final model
python -m src.evaluate   # final test
```

### Run the tests

```bash
python -m pytest
```

The tests cover data validation, the train/test split, leakage, SQL results, metrics, explanations, bad input and
the app itself.

## Project structure

```text
app/          Streamlit app
data/raw/     Original CSV, never edited
docs/         Architecture, model card, deployment guide, screenshots
models/       Trained model and a record of how it was made
notebooks/    01 exploration, 02 baseline, 03 model selection
reports/      Charts and saved results
sql/          Business queries
src/          Reusable code: data, eda, features, train, compare, evaluate, predict
tests/        Automated tests
```

**Tools:** Python, pandas, NumPy, SciPy, scikit-learn, SQL (SQLite), Matplotlib, Seaborn, Plotly, Streamlit, pytest

## Limitations

- **Synthetic data:** the scores say nothing about real customers.
- **Possible leakage in time:** the file has no dates, so inactivity may have been recorded after customers left.
  Without that column, cross-validated ROC-AUC falls to 0.668.
- **Risk is not persuasion:** the model doesn't know who would stay because they were contacted. That needs an A/B test.
- **The test set was not perfectly unseen:** the very first look at the data covered all 10,000 rows. Every
  modelling choice used training data only.

The [model card](docs/model_card.md) covers intended use and risks.

## Data

`netflix_customer_churn_synthetic.csv` has 10,000 synthetic customers and 17 columns. Its original author and licence
have not been confirmed.

## Deployment

See [docs/deployment.md](docs/deployment.md) for publishing the app on Render or Streamlit Community Cloud.
