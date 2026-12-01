"""Step 3 — Clean the application data.

Every check appends a row to a cleaning log (check, column, issue, rows affected, action) so
the decisions are auditable and can be shown in the report and dashboard.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DAYS_EMPLOYED_SENTINEL, ID, TARGET


class CleaningLog:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, check: str, column: str, issue: str, rows: int, action: str) -> None:
        self.rows.append({"check": check, "column": column, "issue": issue,
                          "rows_affected": int(rows), "action": action})

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    miss = df.isna().sum()
    rep = pd.DataFrame({"n_missing": miss, "pct_missing": (miss / len(df) * 100).round(2)})
    return rep[rep.n_missing > 0].sort_values("pct_missing", ascending=False)


def outlier_report(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Tukey IQR fences on a log scale (money is right-skewed) plus extreme-percentile counts."""
    out = []
    for c in cols:
        s = df[c].dropna()
        logs = np.log1p(s.clip(lower=0))
        q1, q3 = logs.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = np.expm1(q1 - 3 * iqr), np.expm1(q3 + 3 * iqr)
        out.append({
            "column": c, "min": s.min(), "p01": s.quantile(0.01), "median": s.median(),
            "p99": s.quantile(0.99), "max": s.max(),
            "n_outliers_3iqr_log": int(((s < lo) | (s > hi)).sum()),
            "n_above_p99_9": int((s > s.quantile(0.999)).sum()),
        })
    return pd.DataFrame(out)


ORG_GROUPS = {
    "Business Entity": "Business entity", "Industry": "Industry", "Trade": "Trade",
    "Transport": "Transport", "XNA": "Not employed / pensioner",
}

EDU_SHORT = {
    "Secondary / secondary special": "Secondary",
    "Higher education": "Higher",
    "Incomplete higher": "Incomplete higher",
    "Lower secondary": "Lower secondary",
    "Academic degree": "Academic degree",
}


def clean_application(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clean dataframe, cleaning log)."""
    df = raw.copy()
    log = CleaningLog()

    # 1. Duplicates --------------------------------------------------------------------------
    n_dup_rows = int(df.duplicated().sum())
    n_dup_ids = int(df[ID].duplicated().sum())
    log.add("Duplicates", "all columns", "Fully duplicated rows", n_dup_rows,
            "Dropped" if n_dup_rows else "None found - no action")
    log.add("Duplicates", ID, "Repeated applicant IDs", n_dup_ids,
            "Kept first" if n_dup_ids else "None found - IDs are unique")
    df = df.drop_duplicates().drop_duplicates(subset=ID)

    # 2. Invalid values ------------------------------------------------------------------------
    sentinel = df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL
    df["FLAG_NOT_EMPLOYED"] = sentinel.astype("int8")
    df.loc[sentinel, "DAYS_EMPLOYED"] = np.nan
    log.add("Invalid values", "DAYS_EMPLOYED", "Sentinel 365243 (~1,000 years) = not employed",
            sentinel.sum(), "Set to NaN; kept signal in FLAG_NOT_EMPLOYED")

    for col, bad in [("CODE_GENDER", "XNA"), ("NAME_FAMILY_STATUS", "Unknown")]:
        mask = df[col].astype(str) == bad
        df[col] = df[col].astype(str).where(~mask, np.nan)
        log.add("Invalid values", col, f"Placeholder '{bad}'", mask.sum(), "Set to missing")

    day_cols = [c for c in df.columns if c.startswith("DAYS_")]
    pos = {c: int((df[c] > 0).sum()) for c in day_cols}
    for c, n in pos.items():
        if n:
            df.loc[df[c] > 0, c] = np.nan
            log.add("Invalid values", c, "Positive 'days before application' (impossible)", n, "Set to NaN")

    bad_annuity = df["AMT_ANNUITY"] > df["AMT_CREDIT"]
    log.add("Invalid values", "AMT_ANNUITY", "Annuity larger than total credit", bad_annuity.sum(),
            "Flagged for review" if bad_annuity.any() else "None found")

    # 3. Types -------------------------------------------------------------------------------
    df["AGE_YEARS"] = (-df["DAYS_BIRTH"] / 365.25).astype("float32")
    df["YEARS_EMPLOYED"] = (-df["DAYS_EMPLOYED"] / 365.25).astype("float32")
    df["YEARS_REGISTRATION"] = (-df["DAYS_REGISTRATION"] / 365.25).astype("float32")
    df["YEARS_ID_PUBLISH"] = (-df["DAYS_ID_PUBLISH"] / 365.25).astype("float32")
    log.add("Incorrect types", "DAYS_*", "Negative day counts are hard to read",
            len(df), "Converted to positive years (AGE_YEARS, YEARS_EMPLOYED, ...)")

    yn = ["FLAG_OWN_CAR", "FLAG_OWN_REALTY"]
    for c in yn:
        df[c] = df[c].astype(str).map({"Y": 1, "N": 0}).astype("int8")
    log.add("Incorrect types", ", ".join(yn), "Y/N text flags", len(df), "Mapped to 1/0 integers")

    cat_cols = df.select_dtypes(["object", "category"]).columns
    for c in cat_cols:
        df[c] = df[c].astype("category")
    log.add("Incorrect types", f"{len(cat_cols)} text columns", "Stored as free text",
            len(df), "Converted to pandas category")

    # 4. Inconsistent categories -------------------------------------------------------------
    org = df["ORGANIZATION_TYPE"].astype(str)
    grouped = org.str.split(r":| Type", regex=True).str[0].str.strip()
    df["ORG_GROUP"] = grouped.replace(ORG_GROUPS).astype("category")
    log.add("Inconsistent categories", "ORGANIZATION_TYPE",
            f"{org.nunique()} labels incl. numbered sub-types ('Industry: type 1..13')",
            int((org != grouped).sum()),
            f"Grouped into {df['ORG_GROUP'].nunique()} ORG_GROUP values; XNA -> 'Not employed / pensioner'")

    df["EDUCATION"] = df["NAME_EDUCATION_TYPE"].astype(str).map(EDU_SHORT).astype("category")
    log.add("Inconsistent categories", "NAME_EDUCATION_TYPE", "Long / inconsistent labels",
            len(df), "Shortened into EDUCATION")

    occ_missing = df["OCCUPATION_TYPE"].isna()
    df["OCCUPATION_TYPE"] = df["OCCUPATION_TYPE"].cat.add_categories("Not stated").fillna("Not stated")
    log.add("Missing values", "OCCUPATION_TYPE", "Missing occupation (informative, not random)",
            occ_missing.sum(), "Filled with explicit 'Not stated' category")

    # 5. Missing values ------------------------------------------------------------------------
    housing = [c for c in df.columns if c.endswith(("_MODE", "_MEDI"))
               and c.replace("_MODE", "_AVG").replace("_MEDI", "_AVG") in df.columns]
    df = df.drop(columns=housing)
    log.add("Missing values", f"{len(housing)} *_MODE / *_MEDI columns",
            "Redundant copies of *_AVG building stats, ~50-70% missing",
            len(df), "Dropped (kept *_AVG versions)")

    for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]:
        df[f"{c}_MISSING"] = df[c].isna().astype("int8")
    log.add("Missing values", "EXT_SOURCE_1/2/3", "External scores missing (EXT_SOURCE_1 ~56%)",
            int(df["EXT_SOURCE_1"].isna().sum()),
            "Not imputed; added *_MISSING flags; EXT_SOURCE_MEAN averages the available scores")

    for c in ["AMT_ANNUITY", "AMT_GOODS_PRICE", "CNT_FAM_MEMBERS"]:
        n = int(df[c].isna().sum())
        if n:
            df[c] = df[c].fillna(df[c].median())
            log.add("Missing values", c, "Small number of missing values", n, "Imputed with median")

    # 6. Outliers ----------------------------------------------------------------------------
    cap = df["AMT_INCOME_TOTAL"].quantile(0.999)
    extreme = df["AMT_INCOME_TOTAL"] > cap
    df["FLAG_INCOME_OUTLIER"] = extreme.astype("int8")
    df["INCOME_CAPPED"] = df["AMT_INCOME_TOTAL"].clip(upper=cap)
    log.add("Outliers", "AMT_INCOME_TOTAL", f"Incomes above the 99.9th percentile ({cap:,.0f})",
            extreme.sum(), "Kept raw value; capped copy INCOME_CAPPED used in ratios and charts")

    kids = df["CNT_CHILDREN"] > 6
    log.add("Outliers", "CNT_CHILDREN", "More than 6 children (plausible but rare)", kids.sum(),
            "Kept; grouped as '3+' in segment analysis")

    df[TARGET] = df[TARGET].astype("int8")
    return df, log.to_frame()
