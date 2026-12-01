"""Step 2 — Obtain and understand the dataset: table profiles and a data dictionary."""
from __future__ import annotations

import pandas as pd

from .config import GRAIN, RAW_TABLES
from .data_loader import count_raw_lines, load_raw

# Business descriptions for the columns used in this analysis.
# (The Kaggle file HomeCredit_columns_description.csv was not included with this copy.)
DESCRIPTIONS = {
    "SK_ID_CURR": "Applicant / current loan ID (join key across tables)",
    "SK_ID_PREV": "ID of a previous Home Credit loan",
    "SK_ID_BUREAU": "ID of a credit reported by the Credit Bureau",
    "TARGET": "1 = client had payment difficulties (late >X days on a first instalment), 0 = all other cases",
    "NAME_CONTRACT_TYPE": "Cash loan or revolving loan",
    "CODE_GENDER": "Gender of the client",
    "FLAG_OWN_CAR": "Client owns a car",
    "FLAG_OWN_REALTY": "Client owns a house or flat",
    "CNT_CHILDREN": "Number of children",
    "AMT_INCOME_TOTAL": "Annual income of the client",
    "AMT_CREDIT": "Credit amount of the loan",
    "AMT_ANNUITY": "Loan annuity (periodic repayment amount)",
    "AMT_GOODS_PRICE": "Price of the goods the loan is for (consumer loans)",
    "NAME_TYPE_SUITE": "Who accompanied the client when applying",
    "NAME_INCOME_TYPE": "Income source (working, pensioner, state servant, ...)",
    "NAME_EDUCATION_TYPE": "Highest education level",
    "NAME_FAMILY_STATUS": "Family status",
    "NAME_HOUSING_TYPE": "Housing situation (own, rented, with parents, ...)",
    "REGION_POPULATION_RELATIVE": "Normalised population of the client's region (higher = more populated)",
    "DAYS_BIRTH": "Client age in days at application (negative, relative to application)",
    "DAYS_EMPLOYED": "Days employed before application (negative); 365243 = not employed",
    "DAYS_REGISTRATION": "Days since the client changed registration",
    "DAYS_ID_PUBLISH": "Days since the client changed their ID document",
    "OWN_CAR_AGE": "Age of the client's car (years)",
    "OCCUPATION_TYPE": "Occupation of the client",
    "CNT_FAM_MEMBERS": "Number of family members",
    "REGION_RATING_CLIENT": "Home Credit's rating of the client's region (1 best - 3 worst)",
    "REGION_RATING_CLIENT_W_CITY": "Region rating taking the city into account (1-3)",
    "WEEKDAY_APPR_PROCESS_START": "Weekday the application was started",
    "HOUR_APPR_PROCESS_START": "Hour the application was started",
    "ORGANIZATION_TYPE": "Type of organisation where the client works",
    "EXT_SOURCE_1": "Normalised score from external data source 1 (0-1, higher = lower risk)",
    "EXT_SOURCE_2": "Normalised score from external data source 2 (0-1, higher = lower risk)",
    "EXT_SOURCE_3": "Normalised score from external data source 3 (0-1, higher = lower risk)",
    "DAYS_LAST_PHONE_CHANGE": "Days since the client changed phone",
    "OBS_30_CNT_SOCIAL_CIRCLE": "Client's social circle observed with 30 DPD default",
    "DEF_30_CNT_SOCIAL_CIRCLE": "Client's social circle defaulted on 30 DPD",
    "AMT_REQ_CREDIT_BUREAU_YEAR": "Credit-bureau enquiries in the year before application",
    "CREDIT_ACTIVE": "Status of the bureau credit (Active, Closed, Sold, Bad debt)",
    "CREDIT_DAY_OVERDUE": "Days past due on the bureau credit at application",
    "AMT_CREDIT_SUM": "Current credit amount of the bureau credit",
    "AMT_CREDIT_SUM_DEBT": "Current debt on the bureau credit",
    "AMT_CREDIT_SUM_OVERDUE": "Current overdue amount on the bureau credit",
    "DAYS_CREDIT": "Days before application the client applied for the bureau credit",
    "MONTHS_BALANCE": "Month relative to application (-1 = most recent month)",
    "STATUS": "Bureau monthly status: C closed, X unknown, 0 no DPD, 1-5 increasing DPD buckets",
    "NAME_CONTRACT_STATUS": "Status of the previous application/contract (Approved, Refused, ...)",
    "DAYS_DECISION": "Days before current application the previous decision was made",
    "AMT_APPLICATION": "Amount the client asked for on the previous application",
    "DAYS_INSTALMENT": "When the instalment was due (days before current application)",
    "DAYS_ENTRY_PAYMENT": "When the instalment was actually paid",
    "AMT_INSTALMENT": "Prescribed instalment amount",
    "AMT_PAYMENT": "Amount actually paid",
    "SK_DPD": "Days past due during the month",
    "SK_DPD_DEF": "Days past due with tolerance (small debts ignored)",
    "AMT_BALANCE": "Credit-card balance during the month",
    "AMT_CREDIT_LIMIT_ACTUAL": "Credit-card limit during the month",
}

_DAY_COLS = ["DAYS_DECISION", "DAYS_CREDIT", "DAYS_INSTALMENT", "MONTHS_BALANCE", "DAYS_BIRTH"]


def _time_span(df: pd.DataFrame) -> str:
    """Describe the time window. Dates are relative (days/months before the application)."""
    for col in _DAY_COLS:
        if col in df.columns and col != "DAYS_BIRTH":
            lo, hi = df[col].min(), df[col].max()
            unit = "months" if col.startswith("MONTHS") else "days"
            years = (hi - lo) / (12 if unit == "months" else 365.25)
            return f"{col}: {lo:,.0f} to {hi:,.0f} {unit} before application (~{years:.1f} yrs)"
    return "Snapshot at application time (no calendar dates; all time fields are relative)"


def profile_tables() -> pd.DataFrame:
    """One row per raw table: size, grain, time span, completeness."""
    rows = []
    for name in RAW_TABLES:
        df = load_raw(name)
        raw_lines = count_raw_lines(name)
        rows.append({
            "table": name,
            "rows": len(df),
            "columns": df.shape[1],
            "rows_dropped_on_load": raw_lines - len(df),
            "unit_of_observation": GRAIN[name],
            "time_period": _time_span(df),
            "applicants_covered": df["SK_ID_CURR"].nunique() if "SK_ID_CURR" in df else None,
            "pct_cells_missing": round(df.isna().mean().mean() * 100, 1),
            "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 1),
        })
        del df
    return pd.DataFrame(rows)


def data_dictionary(df: pd.DataFrame, table: str) -> pd.DataFrame:
    """Column-level dictionary: type, completeness, cardinality, example values, meaning."""
    out = []
    for col in df.columns:
        s = df[col]
        examples = s.dropna().unique()[:3]
        out.append({
            "table": table,
            "column": col,
            "dtype": str(s.dtype),
            "pct_missing": round(s.isna().mean() * 100, 1),
            "n_unique": s.nunique(),
            "example_values": ", ".join(map(str, examples)),
            "description": DESCRIPTIONS.get(col, _infer_description(col)),
        })
    return pd.DataFrame(out)


def _infer_description(col: str) -> str:
    if col.startswith("FLAG_DOCUMENT_"):
        return f"Client provided document {col.split('_')[-1]}"
    if col.endswith(("_AVG", "_MODE", "_MEDI")):
        stat = {"AVG": "average", "MODE": "mode", "MEDI": "median"}[col.rsplit("_", 1)[1]]
        return f"Normalised building info ({stat}) about where the client lives"
    if col.startswith("FLAG_"):
        return "Binary flag: " + col[5:].replace("_", " ").lower()
    if col.startswith(("REG_", "LIVE_")):
        return "Address mismatch flag: " + col.replace("_", " ").lower()
    if col.startswith("AMT_REQ_CREDIT_BUREAU"):
        return "Credit-bureau enquiries in the period " + col.rsplit("_", 1)[1].lower()
    return ""


def known_limitations(profile: pd.DataFrame, app: pd.DataFrame) -> list[str]:
    inst = profile.set_index("table").loc["installments_payments"]
    return [
        f"application_train has {len(app):,} rows - a subset of the 307,511 in the original Kaggle "
        "release; results describe this sample.",
        f"installments_payments.csv is truncated (last line cut mid-row; {inst.rows:,} rows vs ~13.6M "
        f"originally). Payment-behaviour features cover only {inst.applicants_covered:,} applicants.",
        "There are no calendar dates - every time field is relative to the application date, so trends "
        "are measured as 'time before application', not by calendar month/year.",
        "TARGET is a proxy for default (payment difficulties on early instalments), not a full loss outcome.",
        "Only approved loans are observed (selection bias): rejected applicants' outcomes are unknown.",
        "EXT_SOURCE scores are anonymised third-party scores; their construction is unknown.",
        f"{int((app.isna().mean() > 0.5).sum())} application columns are >50% missing "
        "(mostly building/housing statistics).",
    ]
