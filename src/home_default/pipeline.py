"""End-to-end pipeline: Steps 2-5. Run with `python run_pipeline.py` from the project root."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import analysis as A
from .cleaning import clean_application, missing_value_report, outlier_report
from .config import DATA_PROCESSED, DOCS, ID, REPORTS, TARGET
from .data_loader import load_raw
from .features import add_application_features, add_history_flags, build_history_features, previous_application_trend
from .profiling import data_dictionary, known_limitations, profile_tables

TABLES = REPORTS / "tables"
TABLES.mkdir(parents=True, exist_ok=True)


def _save(df: pd.DataFrame, name: str, index: bool = False) -> None:
    df.to_csv(TABLES / f"{name}.csv", index=index)


def step2_understand() -> tuple[pd.DataFrame, pd.DataFrame]:
    profile = profile_tables()
    _save(profile, "step2_table_profile")
    app = load_raw("application_train")
    dd = pd.concat([data_dictionary(load_raw(t), t) for t in
                    ["application_train", "bureau", "bureau_balance", "previous_application",
                     "installments_payments", "POS_CASH_balance", "credit_card_balance"]])
    dd.to_csv(DOCS / "data_dictionary.csv", index=False)
    (DOCS / "known_limitations.md").write_text(
        "# Known limitations\n\n" + "\n".join(f"- {x}" for x in known_limitations(profile, app)) + "\n",
        encoding="utf-8")
    return profile, app


def step3_clean(app: pd.DataFrame) -> pd.DataFrame:
    _save(missing_value_report(app).reset_index(names="column"), "step3_missing_before")
    money = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]
    _save(outlier_report(app, money), "step3_outliers")
    clean, log = clean_application(app)
    _save(log, "step3_cleaning_log")
    _save(missing_value_report(clean).reset_index(names="column"), "step3_missing_after")
    return clean


def build_dataset(clean: pd.DataFrame) -> pd.DataFrame:
    df = add_application_features(clean)
    hist = build_history_features()
    df = df.merge(hist, left_on=ID, right_index=True, how="left")
    df = add_history_flags(df)
    df.to_parquet(DATA_PROCESSED / "applications_model_ready.parquet", index=False)
    return df


def step4_explore(df: pd.DataFrame) -> dict:
    out: dict = {}
    _save(A.descriptive_stats(df), "step4_descriptive", index=True)
    drivers = A.compare_by_target(df)
    _save(drivers, "step4_numeric_drivers")
    tests = A.segment_tests(df)
    _save(tests, "step4_segment_tests")
    seg = pd.concat([A.default_rate_by(df, c) for c in A.SEGMENTS])
    seg["segment"] = seg["segment"].astype(str)
    seg.to_parquet(DATA_PROCESSED / "segment_default_rates.parquet", index=False)
    _save(seg, "step4_segment_default_rates")

    _save(A.rate_trend(df, "AGE_YEARS", np.arange(20, 71, 2)), "step4_trend_age")
    _save(A.rate_trend(df, "YEARS_EMPLOYED", [0, .5, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50]), "step4_trend_employment")
    _save(A.rate_trend(df, "PAYMENT_TO_INCOME", np.arange(0, .61, .05)), "step4_trend_pti")
    _save(previous_application_trend(), "step4_trend_prev_applications")

    dist_cols = ["INCOME_CAPPED", "AMT_CREDIT", "AMT_ANNUITY", "AGE_YEARS", "YEARS_EMPLOYED",
                 "CREDIT_TO_INCOME", "PAYMENT_TO_INCOME", "EXT_SOURCE_MEAN"]
    _save(A.distribution_summary(df, dist_cols), "step4_distributions")

    corr_cols = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "AGE_YEARS", "YEARS_EMPLOYED",
                 "INCOME_CAPPED", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "CREDIT_TO_INCOME",
                 "PAYMENT_TO_INCOME", "LOAN_TO_VALUE", "REGION_RATING_CLIENT", "YEARS_ID_PUBLISH",
                 "BUREAU_ACTIVE_LOANS", "PREV_REFUSAL_RATE", "INST_LATE_RATE"]
    corr = A.correlation_matrix(df, corr_cols)
    _save(corr, "step4_correlation_spearman", index=True)
    _save(A.high_correlation_pairs(corr), "step4_high_correlation_pairs")

    bands = A.risk_bands(df)
    _save(bands, "step4_risk_bands")
    policy = A.policy_summary(bands)
    _save(policy, "step4_policy_tiers")
    flags = A.history_flag_effects(df)
    _save(flags, "step4_history_signals")

    base = df[TARGET].mean()
    top2 = bands[bands.band <= 2]
    out.update({
        "applicants": int(len(df)),
        "defaults": int(df[TARGET].sum()),
        "default_rate": float(base),
        "median_income": float(df.INCOME_CAPPED.median()),
        "median_credit": float(df.AMT_CREDIT.median()),
        "median_payment_to_income": float(df.PAYMENT_TO_INCOME.median()),
        "top_driver": drivers.iloc[0].feature,
        "top_driver_auc": float(drivers.iloc[0].auc),
        "riskiest_20pct_default_capture": float(top2.defaults.sum() / bands.defaults.sum()),
        "riskiest_decile_rate": float(bands.loc[bands.band == 1, "default_rate"].iloc[0]),
        "safest_decile_rate": float(bands.loc[bands.band == 10, "default_rate"].iloc[0]),
    })
    (REPORTS / "key_metrics.json").write_text(json.dumps(out, indent=2))
    return out


def run(charts: bool = True) -> None:
    t = time.time()
    print("Step 2: profiling raw tables ...")
    _, app = step2_understand()
    print(f"  done ({time.time()-t:.0f}s). Step 3: cleaning ...")
    clean = step3_clean(app)
    print(f"  done ({time.time()-t:.0f}s). Building features from related tables ...")
    df = build_dataset(clean)
    print(f"  done ({time.time()-t:.0f}s). Step 4: exploring ...")
    metrics = step4_explore(df)
    print(json.dumps(metrics, indent=2))
    if charts:
        from .charts import make_all_charts
        print(f"Step 5: charts ({time.time()-t:.0f}s) ...")
        make_all_charts(df)
    print(f"Pipeline finished in {time.time()-t:.0f}s")
