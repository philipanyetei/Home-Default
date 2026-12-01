"""Step 5 — Static report charts (PNG, 200 dpi). Each chart answers one business question."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

from . import analysis as A  # noqa: E402
from .cleaning import missing_value_report  # noqa: E402
from .config import FIGURES, REPORTS, TARGET  # noqa: E402
from .theme import (AXIS, BLUE, DIVERGING, FONT, GRID, INK, INK_2, MUTED, ORANGE,  # noqa: E402
                    ORDINAL_BLUE, SURFACE, label)

TABLES = REPORTS / "tables"
pct = PercentFormatter(1.0, decimals=0)


def set_style() -> None:
    plt.rcParams.update({
        "font.family": [FONT, "DejaVu Sans"], "font.size": 10.5, "text.color": INK,
        "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2, "axes.titlesize": 13, "axes.titleweight": "semibold",
        "axes.titlelocation": "left", "axes.titlepad": 40, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.axisbelow": True, "xtick.color": INK_2, "ytick.color": INK_2,
        "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
        "legend.fontsize": 9.5, "lines.linewidth": 2, "lines.solid_capstyle": "round",
        "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": SURFACE,
    })


def _subtitle(ax, text: str) -> None:
    ax.annotate(text, (0, 1), xycoords="axes fraction", xytext=(0, 20), textcoords="offset points",
                color=INK_2, fontsize=9.5, va="bottom")


def _source(fig, text: str = "Source: Home Credit application data (n = 246,009 loans). Default = payment difficulties on early instalments.") -> None:
    fig.text(0.01, -0.02, text, color=INK_2, fontsize=8, ha="left", va="top")


def _save(fig, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def _avg_line(ax, base: float, horizontal_bars: bool = True) -> None:
    if horizontal_bars:
        ax.axvline(base, color=INK_2, lw=1)
        ax.annotate(f"Portfolio avg {base:.1%}", (base, 1), xycoords=("data", "axes fraction"),
                    xytext=(0, 4), textcoords="offset points", color=INK_2, fontsize=8.5, va="bottom", ha="center")
    else:
        ax.axhline(base, color=INK_2, lw=1)
        ax.text(1.0, base, f" Avg {base:.1%}", transform=ax.get_yaxis_transform(),
                color=INK_2, fontsize=8.5, va="center", ha="left")


# --- Step 3: data quality --------------------------------------------------------------------

def chart_missing_values(raw_missing: pd.DataFrame) -> None:
    """Q: Which fields can we trust? Columns with the most missing data before cleaning."""
    top = raw_missing.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6.2))
    ax.barh(top.column, top.pct_missing / 100, color=BLUE, height=0.55)
    ax.xaxis.set_major_formatter(pct)
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.set_title("Housing statistics and external score 1 are mostly missing")
    _subtitle(ax, "Share of applications with no value - top 20 of 67 incomplete columns (before cleaning)")
    ax.tick_params(axis="y", labelsize=8.5)
    _source(fig)
    _save(fig, "01_missing_values")


# --- Step 4/5: segments ------------------------------------------------------------------------

def chart_segment(df: pd.DataFrame, col: str, name: str, title: str, sort: bool = True, top: int | None = None) -> None:
    """Q: Which customer segments default more than average? Ranked bars, above-average emphasised."""
    base = df[TARGET].mean()
    g = A.default_rate_by(df, col)
    g["segment"] = g["segment"].astype(str)
    if sort:
        g = g.sort_values("default_rate", ascending=False)
    if top:
        g = g.head(top)
    g = g.iloc[::-1]
    colors = [ORANGE if r > base * 1.1 else MUTED for r in g.default_rate]
    fig, ax = plt.subplots(figsize=(8, max(3.2, 0.36 * len(g) + 1.4)))
    ax.barh(g.segment, g.default_rate, color=colors, height=0.6)
    ax.errorbar(g.default_rate, g.segment, xerr=[g.default_rate - g.ci_low, g.ci_high - g.default_rate],
                fmt="none", ecolor=INK_2, elinewidth=0.8, capsize=0)
    for y, (r, n) in enumerate(zip(g.default_rate, g.applicants)):
        ax.text(g.ci_high.iloc[y] + 0.003, y, f"{r:.1%}  ·  n={n:,}", va="center", fontsize=8.5, color=INK_2)
    _avg_line(ax, base)
    ax.xaxis.set_major_formatter(pct)
    ax.set_xlim(0, g.ci_high.max() * 1.35)
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    _subtitle(ax, f"Default rate by {label(col).lower()} · orange = >10% above portfolio average · lines = 95% CI")
    _source(fig)
    _save(fig, name)


# --- Trends ------------------------------------------------------------------------------------

def _trend_panel(ax, t: pd.DataFrame, xlabel: str, xfmt=None) -> None:
    t = t[t.applicants >= 300]
    ax.fill_between(t.mid, t.ci_low, t.ci_high, color=BLUE, alpha=0.12, lw=0)
    ax.plot(t.mid, t.default_rate, color=BLUE)
    ax.scatter(t.mid.iloc[[0, -1]], t.default_rate.iloc[[0, -1]], s=40, color=BLUE, edgecolor=SURFACE, lw=2, zorder=3)
    for i in (0, -1):
        ax.annotate(f"{t.default_rate.iloc[i]:.1%}", (t.mid.iloc[i], t.default_rate.iloc[i]),
                    xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=INK)
    ax.yaxis.set_major_formatter(pct)
    ax.set_ylim(0, None)
    ax.set_xlabel(xlabel)
    if xfmt:
        ax.xaxis.set_major_formatter(xfmt)


def chart_trends(df: pd.DataFrame) -> None:
    """Q: How does risk change with age and job tenure?"""
    age = A.rate_trend(df, "AGE_YEARS", np.arange(20, 71, 2))
    emp = A.rate_trend(df, "YEARS_EMPLOYED", [0, .5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    _trend_panel(axes[0], age, "Age at application (years)")
    _trend_panel(axes[1], emp, "Years in current job")
    axes[0].set_title("Default risk more than halves between age 20 and 60, and falls fast in the first years of a job")
    _subtitle(axes[0], "Default rate (line) with 95% confidence band")
    axes[0].set_ylabel("Default rate")
    _source(fig)
    fig.tight_layout()
    _save(fig, "04_trend_age_employment")


def chart_affordability(df: pd.DataFrame) -> None:
    """Q: Does loan affordability predict default? (Payment-to-income and loan-to-value.)"""
    base = df[TARGET].mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, col, xl in [(axes[0], "PTI_BAND", "Annual repayment as % of income"),
                        (axes[1], "CTI_BAND", "Loan amount as multiple of annual income")]:
        g = A.default_rate_by(df, col)
        x = np.arange(len(g))
        ax.bar(x, g.default_rate, color=BLUE, width=0.55)
        ax.errorbar(x, g.default_rate, yerr=[g.default_rate - g.ci_low, g.ci_high - g.default_rate],
                    fmt="none", ecolor=INK_2, elinewidth=0.8)
        ax.set_xticks(x, g.segment.astype(str))
        ax.set_xlabel(xl)
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(pct)
        ax.axhline(base, color=INK_2, lw=1)
    axes[1].text(1.0, base, f" Avg {base:.1%}", transform=axes[1].get_yaxis_transform(), color=INK_2, fontsize=8.5, va="center")
    axes[0].set_title("Affordability ratios move default risk only modestly - the peak is mid-range, not at the top")
    _subtitle(axes[0], "Default rate by affordability band · lines = 95% CI")
    axes[0].set_ylabel("Default rate")
    _source(fig)
    fig.tight_layout()
    _save(fig, "05_affordability")


# --- Distributions -----------------------------------------------------------------------------

def chart_score_distribution(df: pd.DataFrame) -> None:
    """Q: Do external credit scores separate good and bad borrowers?"""
    fig, ax = plt.subplots(figsize=(9, 4.4))
    xs = np.linspace(0, 0.9, 300)
    for tgt, color, name in [(0, BLUE, "Repaid"), (1, ORANGE, "Defaulted")]:
        s = df.loc[df[TARGET] == tgt, "EXT_SOURCE_MEAN"].dropna()
        kde = gaussian_kde(s.sample(min(len(s), 40000), random_state=1))(xs)
        ax.fill_between(xs, kde, color=color, alpha=0.10, lw=0)
        ax.plot(xs, kde, color=color, label=f"{name} (median {s.median():.2f})")
        i = kde.argmax()
        ax.annotate(name, (xs[i], kde[i]), xytext=(0, 8), textcoords="offset points", ha="center", color=INK, fontsize=9.5)
    ax.set_xlabel("Average external credit score (higher = safer)")
    ax.set_ylabel("Density")
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.0))
    ax.set_title("Defaulters cluster at low external scores - the strongest single signal in the data")
    _subtitle(ax, "Distribution of average EXT_SOURCE score by loan outcome")
    _source(fig)
    _save(fig, "06_external_score_distribution")


def chart_driver_ranking(df: pd.DataFrame) -> None:
    """Q: Which numeric factors best separate defaulters from repayers?"""
    d = A.compare_by_target(df).head(15).iloc[::-1]
    colors = [ORANGE if a > 0.5 else BLUE for a in d.auc]
    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    ax.barh([label(f) for f in d.feature], d.separation, color=colors, height=0.55)
    for y, (s, a, cov) in enumerate(zip(d.separation, d.auc, d.coverage_pct)):
        ax.text(s + 0.003, y, f"AUC {a:.2f} · {cov:.0f}% have data", va="center", fontsize=8.5, color=INK_2)
    ax.set_xlim(0, d.separation.max() * 1.45)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Separation power |AUC - 0.5|  (0 = no signal, 0.5 = perfect)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ORANGE, label="Higher value = riskier"), Patch(color=BLUE, label="Higher value = safer")],
              loc="lower right")
    ax.set_title("External scores dominate; age, job tenure and repayment history follow")
    _subtitle(ax, "Single-factor ability to rank defaulters above repayers (Mann-Whitney AUC), top 15")
    _source(fig)
    _save(fig, "07_driver_ranking")


# --- Correlation -------------------------------------------------------------------------------

def chart_correlation() -> None:
    """Q: Which factors move together (redundant), and which relate to default?"""
    corr = pd.read_csv(TABLES / "step4_correlation_spearman.csv", index_col=0)
    names = [label(c) for c in corr.columns]
    vals = corr.values[1:, :-1]                      # drop the trivial diagonal (r = 1)
    rows, cols = names[1:], names[:-1]
    mask = np.triu(np.ones_like(vals, dtype=bool), k=1)
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(np.ma.array(vals, mask=mask), cmap=cmap, vmin=-1, vmax=1)
    for i in range(vals.shape[0]):
        for j in range(i + 1):
            v = vals[i, j]
            if abs(v) >= 0.15:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="#ffffff" if abs(v) > 0.6 else INK)
    ax.set_xticks(range(len(cols)), cols, rotation=55, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(rows)), rows, fontsize=8.5)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK_2, labelsize=8)
    ax.set_title("Loan amounts are near-duplicates; no single factor correlates strongly with default")
    _subtitle(ax, "Spearman rank correlation · red = move together, blue = move opposite · |r| < 0.15 unlabelled")
    _source(fig)
    _save(fig, "08_correlation_heatmap")


# --- Credit history ----------------------------------------------------------------------------

def chart_history_signals(df: pd.DataFrame) -> None:
    """Q: Do past repayment behaviours flag future default? Dumbbell: without vs with the signal."""
    h = A.history_flag_effects(df).iloc[::-1].reset_index(drop=True)
    base = df[TARGET].mean()
    fig, ax = plt.subplots(figsize=(9, 4.4))
    y = np.arange(len(h))
    ax.hlines(y, h.rate_without, h.rate_with, color=AXIS, lw=2)
    ax.scatter(h.rate_without, y, s=70, color=BLUE, edgecolor=SURFACE, lw=2, zorder=3, label="Signal absent")
    ax.scatter(h.rate_with, y, s=70, color=ORANGE, edgecolor=SURFACE, lw=2, zorder=3, label="Signal present")
    for i, r in h.iterrows():
        right = max(r.rate_with, r.rate_without)
        ax.text(right + 0.005, i, f"{r.relative_risk:.1f}x  ({r.share_with:.0%} of applicants)", va="center", fontsize=8.5, color=INK_2)
    ax.set_yticks(y, h.signal)
    ax.xaxis.set_major_formatter(pct)
    ax.set_xlim(0, h[["rate_with", "rate_without"]].max().max() * 1.55)
    ax.grid(axis="y", visible=False)
    _avg_line(ax, base)
    ax.legend(loc="lower right")
    ax.set_title("Current overdue debt doubles default risk; late payments and prior refusals add ~1.5x")
    _subtitle(ax, "Default rate with vs. without each credit-history signal (applicants with that history)")
    _source(fig)
    _save(fig, "09_credit_history_signals")


def chart_prev_trend() -> None:
    """Q: How has applicants' prior borrowing evolved in the years before they applied?"""
    t = pd.read_csv(TABLES / "step4_trend_prev_applications.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 1]})
    ax = axes[0]
    ax.bar(t.YEARS_BEFORE, t.applications, color=BLUE, width=0.55)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1000:.0f}K" if v else "0"))
    ax.set_xlabel("Years before current application")
    ax.grid(axis="x", visible=False)
    ax.set_title("Prior borrowing and refusals both climb in the two years before applying")
    _subtitle(ax, "Previous Home Credit applications (left) and their refusal rate (right)")
    ax.invert_xaxis()
    ax2 = axes[1]
    ax2.plot(t.YEARS_BEFORE, t.refusal_rate, color=BLUE, marker="o", markersize=6, markeredgecolor=SURFACE, markeredgewidth=2)
    ax2.yaxis.set_major_formatter(pct)
    ax2.set_ylim(0, t.refusal_rate.max() * 1.3)
    ax2.set_xlabel("Years before current application")
    ax2.invert_xaxis()
    ax2.annotate(f"{t.refusal_rate.iloc[0]:.0%} refused", (t.YEARS_BEFORE.iloc[0], t.refusal_rate.iloc[0]),
                 xytext=(-6, 10), textcoords="offset points", ha="right", fontsize=9)
    _source(fig, "Source: Home Credit previous_application table (1.41M prior applications). Time is relative to the current application.")
    fig.tight_layout()
    _save(fig, "10_prior_application_trend")


# --- Decision support --------------------------------------------------------------------------

def chart_risk_deciles(df: pd.DataFrame) -> None:
    """Q: If we rank applicants by score, how concentrated are defaults? (Decile bars + capture curve.)"""
    b = A.risk_bands(df)
    base = df[TARGET].mean()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    ax.bar(b.band, b.default_rate, color=ORDINAL_BLUE[::-1], width=0.6)
    for x, r in zip(b.band, b.default_rate):
        if x in (1, 10):
            ax.text(x, r + 0.004, f"{r:.1%}", ha="center", fontsize=9)
    ax.set_xticks(b.band)
    ax.yaxis.set_major_formatter(pct)
    ax.set_xlabel("Risk decile (1 = lowest external score)")
    ax.grid(axis="x", visible=False)
    _avg_line(ax, base, horizontal_bars=False)
    ax.set_title("The riskiest 20% of applicants hold 46% of all defaults")
    _subtitle(ax, "Default rate by risk decile (left) · cumulative share of defaults captured (right)")
    ax2 = axes[1]
    x = np.r_[0, b.cum_share_applicants]
    y = np.r_[0, b.cum_share_defaults]
    ax2.plot([0, 1], [0, 1], color=AXIS, lw=1)
    ax2.text(0.62, 0.56, "Random review", color=INK_2, fontsize=8.5, rotation=34)
    ax2.fill_between(x, x, y, color=BLUE, alpha=0.10, lw=0)
    ax2.plot(x, y, color=BLUE)
    ax2.scatter([0.2], [y[2]], s=60, color=BLUE, edgecolor=SURFACE, lw=2, zorder=3)
    ax2.annotate(f"Review 20% → catch {y[2]:.0%} of defaults", (0.2, y[2]), xytext=(10, -4), textcoords="offset points", fontsize=9)
    ax2.xaxis.set_major_formatter(pct)
    ax2.yaxis.set_major_formatter(pct)
    ax2.set_xlabel("Share of applicants reviewed (riskiest first)")
    ax2.set_ylabel("Share of all defaults captured")
    _source(fig)
    fig.tight_layout()
    _save(fig, "11_risk_deciles_capture")


def chart_policy(df: pd.DataFrame) -> None:
    """Q: What would a 4-tier approval policy look like?"""
    p = A.policy_summary(A.risk_bands(df)).iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 4))
    y = np.arange(len(p))
    h = 0.32
    ax.barh(y + h / 2 + 0.02, p.share_of_applicants, height=h, color=BLUE, label="Share of applicants")
    ax.barh(y - h / 2 - 0.02, p.share_of_defaults, height=h, color=ORANGE, label="Share of defaults")
    for i, r in p.iterrows():
        ax.text(r.share_of_applicants + 0.006, i + h / 2 + 0.02, f"{r.share_of_applicants:.0%}", va="center", fontsize=8.5, color=INK_2)
        ax.text(r.share_of_defaults + 0.006, i - h / 2 - 0.02, f"{r.share_of_defaults:.0%}", va="center", fontsize=8.5, color=INK_2)
        ax.text(0.53, i, f"Default rate {r.default_rate:.1%}", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(y, p.tier)
    ax.xaxis.set_major_formatter(pct)
    ax.set_xlim(0, 0.66)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(p) + 0.1)
    ax.legend(loc="upper left", ncol=2)
    ax.set_title("A score-based policy: 10% of applicants carry 28% of the defaults")
    _subtitle(ax, "Proposed tiers from external-score deciles: 1 decline/review · 2-3 manual · 4-6 conditions · 7-10 auto", )
    _source(fig)
    _save(fig, "12_policy_tiers")


def make_all_charts(df: pd.DataFrame) -> None:
    set_style()
    chart_missing_values(pd.read_csv(TABLES / "step3_missing_before.csv"))
    chart_segment(df, "OCCUPATION_TYPE", "03a_segment_occupation", "Low-skill and manual occupations default most")
    chart_segment(df, "NAME_INCOME_TYPE", "03b_segment_income_type", "Working-income clients default more than pensioners and state servants")
    chart_segment(df, "EDUCATION", "03c_segment_education", "Risk falls steadily with education level")
    chart_segment(df, "EMPLOYMENT_BAND", "03d_segment_employment", "New hires (<2 years) are the riskiest employment group", sort=False)
    chart_segment(df, "NAME_HOUSING_TYPE", "03e_segment_housing", "Renters and clients living with parents carry above-average risk")
    chart_trends(df)
    chart_affordability(df)
    chart_score_distribution(df)
    chart_driver_ranking(df)
    chart_correlation()
    chart_history_signals(df)
    chart_prev_trend()
    chart_risk_deciles(df)
    chart_policy(df)
