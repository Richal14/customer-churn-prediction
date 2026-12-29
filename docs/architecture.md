# Architecture

## Data and model flow

```mermaid
flowchart TD
    subgraph Prepare
        A[data/raw CSV] --> B[src/data.py<br/>validate and split]
        B --> T[train.csv<br/>8,000 customers]
        B --> S[test.csv<br/>2,000 customers]
    end
    subgraph Decide
        T --> C[src/eda.py and SQL<br/>explore]
        T --> D[src/compare.py<br/>choose columns and model]
        T --> E[src/train.py<br/>train final model]
        C --> D
        D --> E
    end
    E --> M[models/<br/>model and metadata]
    subgraph Check
        S --> F[src/evaluate.py<br/>final test]
        M --> F
    end
    subgraph Use
        M --> P[src/predict.py<br/>check, score, explain]
        P --> U[app/streamlit_app.py]
    end
```

## What each file does

| File | Job |
|---|---|
| `src/config.py` | Paths, column names and the cost assumption, in one place |
| `src/data.py` | Loads, validates and splits the data |
| `src/eda.py` | Runs the SQL file and the statistical tests |
| `src/features.py` | Scales and encodes columns inside a pipeline |
| `src/train.py` | Scores the baselines, trains and saves the final model |
| `src/compare.py` | Compares columns and tunes three models |
| `src/evaluate.py` | Threshold, metrics, costs and the final test |
| `src/predict.py` | Checks new data, scores it and explains each result |
| `app/streamlit_app.py` | Screens only; all logic stays in `src/` |
| `app/style.py` | Look of the app: animations, risk dial and risk badge |

## Design decisions

| Decision | Reason |
|---|---|
| Split before learning anything from the data | Test customers can't influence preprocessing or model choices |
| Preprocessing and model in one pipeline | The app processes data exactly as training did, and folds can't leak |
| Logistic Regression | Tied with more complex models, and it can be explained exactly |
| Threshold from costs, not 0.5 | The two kinds of mistake don't cost the same |
| Reject bad rows instead of filling them in | A silent guess could mislead the user |
| Check the scikit-learn version before loading | A model saved by another version may fail or give different results |
| Model file stored in the repository | It is only 4 KB, and the deployed app can start without training |
| No deep learning or language model | This is a small table of numbers; they would add cost, not value |
