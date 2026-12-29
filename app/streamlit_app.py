"""Streamlit app: score one customer or a CSV file.

Run from the project root:  streamlit run app/streamlit_app.py
"""

import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

# Add the project root, so both the app and src packages can be found.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.style import apply_style, hero, risk_badge, risk_gauge  # noqa: E402
from src import config  # noqa: E402
from src.evaluate import best_threshold  # noqa: E402
from src.predict import ChurnPredictor, InputError, ModelNotReadyError, clean_input  # noqa: E402

MAX_ROWS = 20_000
RAISES, LOWERS = "Raises risk", "Lowers risk"

EXAMPLE_FILE = pd.DataFrame(
    {
        "Customer_ID": ["EXAMPLE_1", "EXAMPLE_2", "EXAMPLE_3"],
        "Tenure_Months": [4, 30, 60],
        "Watch_Hours": [3.5, 15.0, 32.0],
        "Days_Inactive": [28, 12, 1],
        "Content_Engagement": [12, 35, 70],
        "Payment_Failures": [2, 0, 0],
        "Support_Tickets": [3, 1, 0],
        "Auto_Renewal": ["No", "Yes", "Yes"],
    }
)


@st.cache_resource
def load_predictor() -> ChurnPredictor:
    """Load the model once instead of on every click."""
    return ChurnPredictor.load()


def effects_chart(predictor: ChurnPredictor, customer: pd.DataFrame) -> alt.Chart:
    """Bars showing what pushes this customer's risk up or down."""
    clean = clean_input(customer)
    effects = predictor.effects(clean).iloc[0]
    data = pd.DataFrame(
        {
            "Input": [predictor.describe(c, clean.iloc[0][c]) for c in effects.index],
            "Effect": effects.to_numpy(),
            "Direction": [RAISES if e > 0 else LOWERS for e in effects],
        }
    )
    order = data.loc[data["Effect"].abs().sort_values(ascending=False).index, "Input"].tolist()
    # Keep the scale centred and at least this wide, so small effects look small.
    limit = max(1.5, float(data["Effect"].abs().max()))
    return (
        alt.Chart(data)
        .mark_bar(size=16, cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "Effect:Q",
                title="Lower risk  \u2190  compared with average  \u2192  higher risk",
                scale=alt.Scale(domain=[-limit, limit]),
                # Log-odds numbers only confuse, so show just the "average" line.
                axis=alt.Axis(labels=False, ticks=False, values=[0]),
            ),
            y=alt.Y("Input:N", sort=order, title=None, axis=alt.Axis(labelLimit=320)),
            color=alt.Color(
                "Direction:N",
                scale=alt.Scale(domain=[RAISES, LOWERS], range=["#eb6263", "#338ced"]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=["Input", "Direction", alt.Tooltip("Effect:Q", format="+.2f")],
        )
        .properties(background="transparent", height=290)
    )


def show_warnings(predictor: ChurnPredictor, customers: pd.DataFrame) -> None:
    unusual = predictor.unusual_values(customers)
    if unusual:
        st.warning("Treat these results with care:\n\n- " + "\n- ".join(unusual))


def single_customer_tab(predictor: ChurnPredictor, threshold: float) -> None:
    with st.form("customer_form"):
        left, right = st.columns(2)
        customer = {
            "Days_Inactive": left.number_input("Days inactive", 0, 365, 11),
            "Content_Engagement": left.number_input("Content engagement score", 0, 100, 36),
            "Watch_Hours": left.number_input("Watch hours", 0.0, 744.0, 18.0, step=0.5),
            "Tenure_Months": left.number_input("Months as a customer", 0, 600, 36),
            "Payment_Failures": right.number_input("Payment failures", 0, 50, 0),
            "Support_Tickets": right.number_input("Support tickets", 0, 100, 1),
            "Auto_Renewal": right.radio("Auto-renewal", ["Yes", "No"], horizontal=True),
        }
        submitted = st.form_submit_button("Calculate risk", type="primary")

    # Remember the customer, so moving the cost slider updates the result.
    if submitted:
        st.session_state["submitted_customer"] = customer
    if "submitted_customer" not in st.session_state:
        st.info("Enter a customer's details, then select **Calculate risk**.")
        return

    data = pd.DataFrame([st.session_state["submitted_customer"]])
    result = predictor.predict(data, threshold).iloc[0]
    left, right = st.columns(2)
    left.plotly_chart(
        risk_gauge(result["Churn_Risk"], threshold), width="stretch", config={"displayModeBar": False}
    )
    with right:
        st.metric("Suggested action", "Contact" if result["Contact"] == "Yes" else "No contact")
        risk_badge(result["Churn_Risk"], threshold)
        st.caption(
            f"We suggest contact when the risk is {threshold:.1%} or higher (white line on the dial)."
        )
    show_warnings(predictor, data)

    st.subheader("What drives this result")
    st.altair_chart(effects_chart(predictor, data), width="stretch")
    st.caption(
        "Compared with the average customer in the training data. "
        "These are patterns the model learned, not proven causes."
    )


def read_upload(file) -> pd.DataFrame:
    """Turn an uploaded file into a table, with clear errors for unreadable files."""
    try:
        data = pd.read_csv(file)
    except pd.errors.EmptyDataError:
        raise InputError("The file is empty.") from None
    except (pd.errors.ParserError, UnicodeDecodeError):
        raise InputError("This file can't be read. Save it as a CSV (UTF-8) and try again.") from None
    if len(data) > MAX_ROWS:
        raise InputError(f"The file has {len(data):,} rows. The limit is {MAX_ROWS:,}.")
    return data


def file_tab(predictor: ChurnPredictor, threshold: float) -> None:
    st.write("The file needs these columns: " + ", ".join(f"`{c}`" for c in config.FINAL_FEATURES))
    st.download_button(
        "Download example file",
        EXAMPLE_FILE.to_csv(index=False).encode("utf-8"),
        "example_customers.csv",
        "text/csv",
    )
    file = st.file_uploader("Customer CSV", type="csv")
    if file is None:
        return

    try:
        customers = read_upload(file)
        results = predictor.predict(customers, threshold)
    except InputError as error:
        st.error("Please fix the file and upload it again:\n\n- " + str(error).replace("\n", "\n- "))
        st.caption("Row 1 is the first customer, below the column names.")
        return

    to_contact = int((results["Contact"] == "Yes").sum())
    left, middle, right = st.columns(3)
    left.metric("Customers", f"{len(results):,}")
    middle.metric("Suggested contacts", f"{to_contact:,}")
    right.metric("Average risk", f"{results['Churn_Risk'].mean():.0%}")
    show_warnings(predictor, customers)

    st.subheader("Riskiest customers first")
    first = [c for c in (config.ID_COLUMN, "Churn_Risk", "Contact", "Main_Reasons") if c in results]
    st.dataframe(
        results[first + [c for c in results.columns if c not in first]],
        hide_index=True,
        width="stretch",
        column_config={
            "Customer_ID": "Customer",
            "Churn_Risk": st.column_config.NumberColumn("Churn risk", format="percent"),
            "Main_Reasons": st.column_config.TextColumn("Main reasons", width="large"),
        },
    )
    st.download_button(
        "Download results",
        results.to_csv(index=False).encode("utf-8"),
        "churn_results.csv",
        "text/csv",
        type="primary",
    )


def about_tab(predictor: ChurnPredictor) -> None:
    st.markdown(
        f"""
**Model:** Logistic Regression, trained on {predictor.metadata["training_customers"]:,} synthetic customers.
It doesn't use age, gender, region or plan.
"""
    )
    if config.TEST_RESULTS_PATH.exists():
        test = json.loads(config.TEST_RESULTS_PATH.read_text(encoding="utf-8"))
        left, middle, right = st.columns(3)
        left.metric("ROC-AUC", f"{test['roc_auc']:.2f}")
        middle.metric("Churners caught", f"{test['recall']:.0%}")
        right.metric("Flagged who churn", f"{test['precision']:.0%}")
        st.caption(
            f"Measured on {test['customers']:,} unseen customers at a "
            f"{test['threshold']:.1%} threshold. ROC-AUC: 0.5 is guessing, 1.0 is perfect."
        )
    st.markdown(
        """
**Limitations**
- The data is synthetic. This is a learning project, not affiliated with Netflix, and it
  must not be used for decisions about real customers.
- Inactivity may have been recorded after customers left, which would make the model look better than it is.
- The model estimates who may leave. It doesn't know whether contacting them would help.
"""
    )


def main() -> None:
    st.set_page_config(page_title="Customer churn risk", page_icon=":material/monitoring:")
    apply_style()
    hero("Customer churn risk", "Estimate which streaming subscribers may cancel, and see why.")

    try:
        predictor = load_predictor()
    except ModelNotReadyError as error:
        st.error(str(error))
        st.stop()

    with st.sidebar:
        st.header("When to contact")
        ratio = st.slider(
            "Cost of missing a churner, compared with one unneeded contact",
            min_value=1.0,
            max_value=5.0,
            value=config.MISSED_CHURNER_COST / config.UNNEEDED_CONTACT_COST,
            step=0.5,
            format="%.1fx",
        )
        threshold = best_threshold(ratio, 1)
        st.metric("Contact at or above", f"{threshold:.1%} risk")
        st.caption("The 2x default is an assumption. A higher cost means contacting more customers.")

    one, many, about = st.tabs(["One customer", "Customer file", "About the model"])
    with one:
        single_customer_tab(predictor, threshold)
    with many:
        file_tab(predictor, threshold)
    with about:
        about_tab(predictor)


main()
