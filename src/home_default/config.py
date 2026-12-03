"""Project paths and shared constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
DOCS = ROOT / "docs"

for _p in (DATA_INTERIM, DATA_PROCESSED, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

RAW_TABLES = {
    "application_train": "application_train.csv",
    "application_test": "application_test.csv",
    "bureau": "bureau.csv",
    "bureau_balance": "bureau_balance.csv",
    "previous_application": "previous_application.csv",
    "installments_payments": "installments_payments.csv",
    "POS_CASH_balance": "POS_CASH_balance.csv",
    "credit_card_balance": "credit_card_balance.csv",
}

# Unit of observation for every table (Step 2 documentation).
GRAIN = {
    "application_train": "One loan application (SK_ID_CURR), with known outcome TARGET",
    "application_test": "One loan application (SK_ID_CURR), outcome unknown",
    "bureau": "One prior credit at another institution (SK_ID_BUREAU) per applicant",
    "bureau_balance": "One month of one bureau credit (SK_ID_BUREAU x MONTHS_BALANCE)",
    "previous_application": "One prior Home Credit application (SK_ID_PREV)",
    "installments_payments": "One instalment payment on a prior Home Credit loan",
    "POS_CASH_balance": "One month of one prior POS/cash loan (SK_ID_PREV x MONTHS_BALANCE)",
    "credit_card_balance": "One month of one prior credit card (SK_ID_PREV x MONTHS_BALANCE)",
}

# Sentinel value Home Credit uses for "not employed / pensioner" in DAYS_EMPLOYED.
DAYS_EMPLOYED_SENTINEL = 365243

TARGET = "TARGET"
ID = "SK_ID_CURR"
