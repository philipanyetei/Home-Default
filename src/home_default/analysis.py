"""Step 4 — Explore the data: descriptive stats, group comparisons, trends, distributions, correlation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .config import TARGET

KEY_NUMERIC = [
    "AGE_YEARS", "YEARS_EMPLOYED", "INCOME_CAPPED", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
    "CREDIT_TO_INCOME", "PAYMENT_TO_INCOME", "LOAN_TO_VALUE", "CREDIT_TO_ANNUITY",
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_SOURCE_MEAN",
    "REGION_RATING_CLIENT", "YEARS_ID_PUBLISH", "YEARS_REGISTRATION",
    "BUREAU_LOANS", "BUREAU_ACTIVE_LOANS", "BUREAU_DEBT_RATIO", "BUREAU_EVER_LATE",
    "PREV_APPS", "PREV_REFUSAL_RATE", "INST_LATE_RATE", "INST_UNDERPAID_RATE",
    "POS_DPD_RATE", "CC_UTILIZATION",
]

SEGMENTS = [
    "NAME_CONTRACT_TYPE", "CODE_GENDER", "NAME_INCOME_TYPE", "EDUCATION", "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "ORG_GROUP", "AGE_BAND", "EMPLOYMENT_BAND",
    "INCOME_BAND", "CHILDREN", "REGION_RATING_CLIENT", "FLAG_OWN_CAR", "FLAG_OWN_REALTY",
]


# --- Descriptive -----------------------------------------------------------------------------

def descriptive_stats(df: pd.DataFrame, cols: list[str] = KEY_NUMERIC) -> pd.DataFrame:
    cols = [c for c in cols if c in df]
    d = df[cols].describe(percentiles=[.25, .5, .75]).T
    d["pct_missing"] = df[cols].isna().mean() * 100
    d["skew"] = df[cols].skew()
    return d.round(3)


def compare_by_target(df: pd.DataFrame, cols: list[str] = KEY_NUMERIC) -> pd.DataFrame:
    """Median for repaid vs default, Mann-Whitney p-value, and single-feature AUC.

    AUC = P(score of a random defaulter > score of a random repayer). 0.5 = no signal.
    We report |AUC - 0.5| as 'separation' so negative drivers rank alongside positive ones.
    """
    rows = []
    for c in cols:
        if c not in df:
            continue
        s = df[[c, TARGET]].dropna()
        a, b = s.loc[s[TARGET] == 1, c], s.loc[s[TARGET] == 0, c]
        if len(a) < 30 or len(b) < 30:
            continue
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        auc = u / (len(a) * len(b))
        rows.append({"feature": c, "median_repaid": b.median(), "median_default": a.median(),
                     "coverage_pct": len(s) / len(df) * 100, "auc": auc,
                     "separation": abs(auc - 0.5), "direction": "higher = riskier" if auc > .5 else "higher = safer",
                     "p_value": p})
    return pd.DataFrame(rows).sort_values("separation", ascending=False).reset_index(drop=True)


# --- Group comparisons ---------------------------------------------------------------------------

def wilson_ci(k: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def default_rate_by(df: pd.DataFrame, col: str, min_n: int = 200) -> pd.DataFrame:
    """Default rate per category with 95% CI and lift versus the portfolio."""
    base = df[TARGET].mean()
    g = df.groupby(col, observed=True)[TARGET].agg(applicants="size", defaults="sum").reset_index()
    g = g[g.applicants >= min_n].copy()
    g["default_rate"] = g.defaults / g.applicants
    g["ci_low"], g["ci_high"] = wilson_ci(g.defaults.values, g.applicants.values)
    g["share_of_applicants"] = g.applicants / len(df)
    g["lift"] = g.default_rate / base
    g = g.rename(columns={col: "segment"})
    g.insert(0, "variable", col)
    return g


def segment_tests(df: pd.DataFrame, cols: list[str] = SEGMENTS) -> pd.DataFrame:
    """Chi-square test of independence + Cramér's V (effect size) for each segment variable."""
    rows = []
    for c in cols:
        ct = pd.crosstab(df[c], df[TARGET])
        if min(ct.shape) < 2:          # a filter can leave a single group - nothing to test
            continue
        chi2, p, _, _ = stats.chi2_contingency(ct)
        v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
        rates = df.groupby(c, observed=True)[TARGET].mean()
        rows.append({"variable": c, "n_groups": ct.shape[0], "chi2": chi2, "p_value": p, "cramers_v": v,
                     "min_rate": rates.min(), "max_rate": rates.max(),
                     "spread_pts": (rates.max() - rates.min()) * 100})
    return pd.DataFrame(rows).sort_values("cramers_v", ascending=False).reset_index(drop=True)


# --- Trend analysis ----------------------------------------------------------------------------

def rate_trend(df: pd.DataFrame, col: str, bins: list[float] | np.ndarray) -> pd.DataFrame:
    """Default rate along a continuous variable (e.g. age), using fixed bins."""
    cut = pd.cut(df[col], bins)
    g = df.groupby(cut, observed=True)[TARGET].agg(applicants="size", defaults="sum").reset_index()
    g["mid"] = g[col].apply(lambda iv: iv.mid).astype(float)
    g["default_rate"] = g.defaults / g.applicants
    g["ci_low"], g["ci_high"] = wilson_ci(g.defaults.values, g.applicants.values)
    return g


# --- Distribution analysis -----------------------------------------------------------------------

def distribution_summary(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = df[c].dropna()
        rows.append({"feature": c, "skew": stats.skew(s), "kurtosis": stats.kurtosis(s),
                     "p01": s.quantile(.01), "median": s.median(), "p99": s.quantile(.99),
                     "shape": "right-skewed" if stats.skew(s) > 1 else
                              "left-skewed" if stats.skew(s) < -1 else "roughly symmetric"})
    return pd.DataFrame(rows)


# --- Correlation -------------------------------------------------------------------------------

def correlation_matrix(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Spearman (rank) correlation — robust to the heavy skew in money amounts."""
    return df[cols + [TARGET]].corr(method="spearman")


def high_correlation_pairs(corr: pd.DataFrame, threshold: float = 0.7) -> pd.DataFrame:
    c = corr.drop(index=TARGET, columns=TARGET)
    mask = np.triu(np.ones(c.shape, dtype=bool), k=1)
    pairs = c.where(mask).stack().reset_index()
    pairs.columns = ["feature_a", "feature_b", "spearman"]
    return pairs[pairs.spearman.abs() >= threshold].sort_values("spearman", key=abs, ascending=False)


# --- Risk banding (decision support) -------------------------------------------------------------

def risk_bands(df: pd.DataFrame, score: str = "EXT_SOURCE_MEAN", n: int = 10) -> pd.DataFrame:
    """Rank applicants by score into n equal bands (1 = riskiest) and measure default capture.

    Answers: "If we review/decline the riskiest X% of applicants, what share of defaults do we catch?"
    """
    s = df[[score, TARGET]].dropna()
    s["band"] = pd.qcut(s[score].rank(method="first"), n, labels=range(1, n + 1)).astype(int)
    g = s.groupby("band").agg(applicants=(TARGET, "size"), defaults=(TARGET, "sum"),
                              score_min=(score, "min"), score_max=(score, "max")).reset_index()
    g["default_rate"] = g.defaults / g.applicants
    g["cum_share_applicants"] = g.applicants.cumsum() / g.applicants.sum()
    g["cum_share_defaults"] = g.defaults.cumsum() / g.defaults.sum()
    g["lift"] = g.default_rate / s[TARGET].mean()
    return g


POLICY_TIERS = {  # decile band -> proposed action
    1: "Decline / senior review", 2: "Manual review", 3: "Manual review",
    4: "Approve with conditions", 5: "Approve with conditions", 6: "Approve with conditions",
    7: "Auto-approve", 8: "Auto-approve", 9: "Auto-approve", 10: "Auto-approve",
}


def policy_summary(bands: pd.DataFrame) -> pd.DataFrame:
    b = bands.assign(tier=bands.band.map(POLICY_TIERS))
    order = list(dict.fromkeys(POLICY_TIERS.values()))
    t = b.groupby("tier").agg(applicants=("applicants", "sum"), defaults=("defaults", "sum")).reindex(order)
    t["share_of_applicants"] = t.applicants / t.applicants.sum()
    t["default_rate"] = t.defaults / t.applicants
    t["share_of_defaults"] = t.defaults / t.defaults.sum()
    return t.reset_index()


def history_flag_effects(df: pd.DataFrame) -> pd.DataFrame:
    """Default rate with vs without each credit-history warning sign (applicants with the data only)."""
    flags = {
        "Overdue on a bureau credit now": "BUREAU_ANY_OVERDUE",
        "Ever late on a bureau credit": "BUREAU_EVER_LATE",
        "Refused by Home Credit before": "PREV_ANY_REFUSED",
        ">=10% of past instalments late": "INST_EVER_LATE_10PCT",
        "No credit-bureau record": "NO_BUREAU",
        "Not employed / pensioner": "FLAG_NOT_EMPLOYED",
    }
    d = df.assign(NO_BUREAU=1 - df["HAS_BUREAU_HISTORY"])
    rows = []
    for label, col in flags.items():
        s = d[[col, TARGET]].dropna()
        yes, no = s[s[col] == 1][TARGET], s[s[col] == 0][TARGET]
        rows.append({"signal": label, "column": col, "rate_with": yes.mean(), "rate_without": no.mean(),
                     "n_with": len(yes), "share_with": len(yes) / len(s),
                     "relative_risk": yes.mean() / no.mean()})
    return pd.DataFrame(rows).sort_values("relative_risk", ascending=False).reset_index(drop=True)
