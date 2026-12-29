"""Run the Streamlit app without a browser and check what users would see."""

import pytest
from streamlit.testing.v1 import AppTest

from src import config

APP = str(config.PROJECT_ROOT / "app" / "streamlit_app.py")

pytestmark = pytest.mark.skipif(
    not config.MODEL_PATH.exists(), reason="No saved model. Run: python -m src.train"
)


@pytest.fixture
def app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=30).run()


def metric(app: AppTest, label: str) -> str:
    return next(m.value for m in app.metric if m.label == label)


def upload(app: AppTest, text: str) -> AppTest:
    app.file_uploader[0].set_value(("customers.csv", text.encode(), "text/csv"))
    return app.run()


HEADER = ",".join(["Customer_ID", *config.FINAL_FEATURES])


def test_app_starts_without_errors(app):
    assert not app.exception
    assert metric(app, "Contact at or above") == "33.3% risk"


def test_single_customer_flow(app):
    app.number_input[0].set_value(40)  # days inactive
    app.button[0].click().run()
    assert not app.exception
    assert metric(app, "Suggested action") == "Contact"


def test_slider_updates_an_existing_result(app):
    app.button[0].click().run()
    assert metric(app, "Suggested action") == "No contact"
    app.slider[0].set_value(5.0).run()
    assert metric(app, "Suggested action") == "Contact"


def test_good_file_is_scored(app):
    upload(app, f"{HEADER}\nA,4,3.5,28,12,2,3,No\nB,60,32,1,70,0,0,Yes\n")
    assert not app.exception and not app.error
    assert metric(app, "Customers") == "2"
    assert metric(app, "Suggested contacts") == "1"


@pytest.mark.parametrize(
    "text, message",
    [
        ("", "empty"),
        ("a,b\n1,2\n", "Missing columns"),
        (f"{HEADER}\n", "no customers"),
        (f"{HEADER}\nA,4,oops,28,12,2,3,No\n", "Watch_Hours is not a number in row 1"),
    ],
)
def test_bad_files_show_a_message_instead_of_crashing(app, text, message):
    upload(app, text)
    assert not app.exception
    assert message in app.error[0].value
