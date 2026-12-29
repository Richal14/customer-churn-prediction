"""Project settings in one place: paths, column names and constants."""

from pathlib import Path

# Paths are built from this file's location, so they work from any folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "netflix_customer_churn_synthetic.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TRAIN_PATH = PROCESSED_DIR / "train.csv"
TEST_PATH = PROCESSED_DIR / "test.csv"

# Reproducibility: the same seed always gives the same split.
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Columns
ID_COLUMN = "Customer_ID"
TARGET = "Churn"
TARGET_MAP = {"No": 0, "Yes": 1}

NUMERIC_COLUMNS = [
    "Age",
    "Monthly_Fee",
    "Tenure_Months",
    "Watch_Hours",
    "Days_Inactive",
    "Content_Engagement",
    "Payment_Failures",
    "Support_Tickets",
    "Device_Count",
    "Profile_Count",
    "Last_Login_Days",
]

# Every category we expect. Anything else fails validation.
ALLOWED_CATEGORIES = {
    "Gender": {"Male", "Female", "Non-binary", "Prefer not to say"},
    "Subscription_Type": {"Basic", "Standard", "Premium"},
    "Auto_Renewal": {"Yes", "No"},
    "Region": {"North", "South", "East", "West", "Central"},
}

# Model inputs. Milestone 2 showed two repeats, so we keep one column of each pair:
#   Last_Login_Days overlaps with Days_Inactive (correlation 0.91)
#   Monthly_Fee is fixed by Subscription_Type
# Customer_ID is only a label, so it is never a model input.
REDUNDANT_COLUMNS = ["Last_Login_Days", "Monthly_Fee"]
NUMERIC_FEATURES = [c for c in NUMERIC_COLUMNS if c not in REDUNDANT_COLUMNS]
CATEGORICAL_FEATURES = list(ALLOWED_CATEGORIES)
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Cross-validation
CV_FOLDS = 5

# ---- Final model (chosen in Milestone 4 using training data only) ----
# Behaviour columns only: the other six added nothing and include sensitive ones.
FINAL_FEATURES = [
    "Tenure_Months",
    "Watch_Hours",
    "Days_Inactive",
    "Content_Engagement",
    "Payment_Failures",
    "Support_Tickets",
    "Auto_Renewal",
]

# ASSUMPTION, not a fact from the data: missing a churner costs twice as much as
# contacting someone who would have stayed. Change it if the business says otherwise.
MISSED_CHURNER_COST = 2.0
UNNEEDED_CONTACT_COST = 1.0

MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
TEST_RESULTS_PATH = PROJECT_ROOT / "reports" / "test_results.json"
