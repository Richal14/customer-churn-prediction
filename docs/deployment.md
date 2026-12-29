# Deploy the app

The app can run on Render or on Streamlit Community Cloud. You only need one of them.

## Option 1: Render

Render can deploy from a private GitHub repository and gives the app a public address.

1. Sign in at [dashboard.render.com](https://dashboard.render.com) and connect GitHub.
2. Select **New**, then **Web Service**, and choose the `customer-churn-prediction` repository.
3. Fill in:

   | Field | Value |
   |---|---|
   | Language | Python |
   | Branch | `main` |
   | Build Command | `pip install -r requirements.txt` |
   | Start Command | `streamlit run app/streamlit_app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true` |
   | Compute plan | Free |
   | Environment variable | `PYTHON_VERSION` = `3.14.3` |
   | Health check path (Advanced) | `/_stcore/health` |

4. Select **Deploy web service** and wait for the build.

The same settings are stored in `render.yaml`.

**Free plan:** the app goes to sleep after 15 minutes without visitors, and the next visit takes about a minute to load.
See [Render's free plan limits](https://render.com/docs/free).

## Option 2: Streamlit Community Cloud

The app runs straight from a GitHub repository. Steps checked against the
[official guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) in December 2026.

### Before you start

- The project is on GitHub.
- `python -m pytest` passes.
- `models/churn_model.joblib` and `models/model_metadata.json` are in the repository.

### Steps

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Select **Create app**, then **Yup, I have an app**.
3. Fill in:

   | Field | Value |
   |---|---|
   | Repository | `<your-username>/customer-churn-prediction` |
   | Branch | `main` |
   | File path | `app/streamlit_app.py` |
   | App URL | A short name you like |

4. Open **Advanced settings** and choose Python **3.14**, the version this project was tested with.
   The default is 3.12. No secrets are needed. To change the Python version later, you have
   to delete the app and deploy it again.
5. Deploy, wait for the build, then test the app.

## Check the live app

- **One customer:** select **Calculate risk**. The default customer should show 24%.
- **Customer file:** download the example file and upload it. `EXAMPLE_1` should show about 93% and be the only suggested contact.
- **About the model:** ROC-AUC should show 0.70.

## If the build fails

| Message | Fix |
|---|---|
| A package can't be installed | Check the Python version you chose. If you change it, delete and redeploy the app |
| `No module named 'src'` | Check that the file path is `app/streamlit_app.py` and `src/` is in the repository |
| Model saved with another scikit-learn version | Keep the exact versions in `requirements.txt` |

## Privacy

Don't upload real customer data to the public demo.
