"""Business features: affordability ratios, segments, and credit-history aggregates per applicant."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ID
from .data_loader import load_raw


# --- Application-level features ---------------------------------------------------------------

def add_application_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    inc = df["INCOME_CAPPED"]
    df["CREDIT_TO_INCOME"] = df["AMT_CREDIT"] / inc
    df["PAYMENT_TO_INCOME"] = df["AMT_ANNUITY"] / inc            # annual repayment burden
    df["LOAN_TO_VALUE"] = df["AMT_CREDIT"] / df["AMT_GOODS_PRICE"]
    df["CREDIT_TO_ANNUITY"] = df["AMT_CREDIT"] / df["AMT_ANNUITY"]   # proxy for loan length
    df["INCOME_PER_PERSON"] = inc / df["CNT_FAM_MEMBERS"].clip(lower=1)
    df["EMPLOYED_TO_AGE"] = df["YEARS_EMPLOYED"] / df["AGE_YEARS"]
    ext = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    df["EXT_SOURCE_MEAN"] = df[ext].mean(axis=1)
    df["N_EXT_SOURCES"] = df[ext].notna().sum(axis=1).astype("int8")

    # Segments for group comparison.
    df["AGE_BAND"] = pd.cut(df["AGE_YEARS"], [20, 25, 30, 35, 40, 45, 50, 55, 60, 70],
                            right=False, labels=["20-24", "25-29", "30-34", "35-39", "40-44",
                                                 "45-49", "50-54", "55-59", "60+"])
    df["EMPLOYMENT_BAND"] = pd.cut(df["YEARS_EMPLOYED"], [-0.01, 1, 2, 5, 10, 20, 50],
                                   labels=["<1 yr", "1-2 yrs", "2-5 yrs", "5-10 yrs", "10-20 yrs", "20+ yrs"])
    df["EMPLOYMENT_BAND"] = df["EMPLOYMENT_BAND"].cat.add_categories("Not employed")
    df.loc[df["FLAG_NOT_EMPLOYED"] == 1, "EMPLOYMENT_BAND"] = "Not employed"
    df["INCOME_BAND"] = pd.qcut(df["INCOME_CAPPED"], 5,
                                labels=["Q1 lowest", "Q2", "Q3", "Q4", "Q5 highest"])
    df["CHILDREN"] = pd.cut(df["CNT_CHILDREN"], [-1, 0, 1, 2, 100], labels=["0", "1", "2", "3+"])
    df["PTI_BAND"] = pd.cut(df["PAYMENT_TO_INCOME"], [0, .1, .15, .2, .25, .3, .4, np.inf],
                            labels=["<10%", "10-15%", "15-20%", "20-25%", "25-30%", "30-40%", "40%+"])
    df["CTI_BAND"] = pd.cut(df["CREDIT_TO_INCOME"], [0, 1, 2, 3, 4, 5, 7, np.inf],
                            labels=["<1x", "1-2x", "2-3x", "3-4x", "4-5x", "5-7x", "7x+"])
    return df


# --- Credit-history aggregates (one row per applicant) ----------------------------------------

def bureau_features() -> pd.DataFrame:
    b = load_raw("bureau")
    bb = load_raw("bureau_balance")
    late = bb["STATUS"].astype(str).isin(list("12345"))
    bb_agg = (bb.assign(LATE=late).groupby("SK_ID_BUREAU", observed=True)["LATE"]
                .agg(["mean", "max"]).rename(columns={"mean": "late_share", "max": "ever_late"}))
    b = b.merge(bb_agg, on="SK_ID_BUREAU", how="left")

    active = b["CREDIT_ACTIVE"].astype(str) == "Active"
    overdue = (b["CREDIT_DAY_OVERDUE"] > 0) | (b["AMT_CREDIT_SUM_OVERDUE"].fillna(0) > 0)
    g = b.assign(ACTIVE=active, OVERDUE=overdue,
                 BAD_DEBT=b["CREDIT_ACTIVE"].astype(str) == "Bad debt",
                 DEBT_ACTIVE=b["AMT_CREDIT_SUM_DEBT"].where(active),
                 CREDIT_ACTIVE_AMT=b["AMT_CREDIT_SUM"].where(active)).groupby(ID)
    out = pd.DataFrame({
        "BUREAU_LOANS": g.size(),
        "BUREAU_ACTIVE_LOANS": g["ACTIVE"].sum(),
        "BUREAU_ANY_OVERDUE": g["OVERDUE"].max().astype("int8"),
        "BUREAU_BAD_DEBT": g["BAD_DEBT"].max().astype("int8"),
        "BUREAU_ACTIVE_DEBT": g["DEBT_ACTIVE"].sum(),
        "BUREAU_DEBT_RATIO": g["DEBT_ACTIVE"].sum() / g["CREDIT_ACTIVE_AMT"].sum().replace(0, np.nan),
        "BUREAU_YEARS_SINCE_LAST": -g["DAYS_CREDIT"].max() / 365.25,
        "BUREAU_EVER_LATE": g["ever_late"].max().astype(float),
    })
    return out


def previous_application_features() -> pd.DataFrame:
    p = load_raw("previous_application")
    status = p["NAME_CONTRACT_STATUS"].astype(str)
    g = p.assign(REFUSED=status == "Refused", APPROVED=status == "Approved").groupby(ID)
    return pd.DataFrame({
        "PREV_APPS": g.size(),
        "PREV_APPROVED": g["APPROVED"].sum(),
        "PREV_REFUSED": g["REFUSED"].sum(),
        "PREV_REFUSAL_RATE": g["REFUSED"].mean(),
        "PREV_ANY_REFUSED": g["REFUSED"].max().astype("int8"),
    })


def installment_features() -> pd.DataFrame:
    i = load_raw("installments_payments").dropna(subset=["DAYS_ENTRY_PAYMENT"])
    late_days = i["DAYS_ENTRY_PAYMENT"] - i["DAYS_INSTALMENT"]
    g = i.assign(LATE=late_days > 0,
                 UNDERPAID=i["AMT_PAYMENT"] < i["AMT_INSTALMENT"] * 0.99,
                 LATE_DAYS=late_days.clip(lower=0)).groupby(ID)
    return pd.DataFrame({
        "INST_PAYMENTS": g.size(),
        "INST_LATE_RATE": g["LATE"].mean(),
        "INST_UNDERPAID_RATE": g["UNDERPAID"].mean(),
        "INST_MAX_DAYS_LATE": g["LATE_DAYS"].max(),
    })


def pos_cash_features() -> pd.DataFrame:
    pc = load_raw("POS_CASH_balance")
    g = pc.assign(DPD=pc["SK_DPD_DEF"] > 0).groupby(ID)
    return pd.DataFrame({"POS_MONTHS": g.size(), "POS_DPD_RATE": g["DPD"].mean()})


def credit_card_features() -> pd.DataFrame:
    cc = load_raw("credit_card_balance")
    util = (cc["AMT_BALANCE"] / cc["AMT_CREDIT_LIMIT_ACTUAL"].replace(0, np.nan)).clip(0, 2)
    g = cc.assign(UTIL=util, DPD=cc["SK_DPD_DEF"] > 0).groupby(ID)
    return pd.DataFrame({"CC_UTILIZATION": g["UTIL"].mean(), "CC_DPD_RATE": g["DPD"].mean()})


def build_history_features() -> pd.DataFrame:
    parts = [bureau_features(), previous_application_features(), installment_features(),
             pos_cash_features(), credit_card_features()]
    return pd.concat(parts, axis=1)


def add_history_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Human-readable yes/no/unknown history segments used in the dashboard and charts."""
    df = df.copy()
    df["HAS_BUREAU_HISTORY"] = df["BUREAU_LOANS"].notna().astype("int8")
    df["HAS_PREV_HOME_CREDIT"] = df["PREV_APPS"].notna().astype("int8")
    df["INST_EVER_LATE_10PCT"] = np.where(df["INST_LATE_RATE"].isna(), np.nan,
                                          (df["INST_LATE_RATE"] >= 0.10).astype(float))
    return df


def previous_application_trend() -> pd.DataFrame:
    """Volume and refusal rate of prior applications by years before the current application."""
    p = load_raw("previous_application")
    p = p.assign(YEARS_BEFORE=(-p["DAYS_DECISION"] // 365).astype(int),
                 REFUSED=p["NAME_CONTRACT_STATUS"].astype(str) == "Refused")
    t = (p.groupby("YEARS_BEFORE")
          .agg(applications=("REFUSED", "size"), refusal_rate=("REFUSED", "mean"))
          .reset_index())
    return t[t.YEARS_BEFORE <= 7]
