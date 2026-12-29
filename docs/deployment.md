# Deploy the app on Streamlit Community Cloud

The app runs straight from a GitHub repository. Steps checked against the
[official guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) in December 2026.

## Before you start

- The project is on GitHub.
- `python -m pytest` passes.
- `models/churn_model.joblib` and `models/model_metadata.json` are in the repository.

## Steps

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
