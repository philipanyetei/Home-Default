"""Home Credit Default Risk — interactive dashboard.

Run from the project root:   streamlit run dashboard/app.py
Requires `python run_pipeline.py` to have produced data/processed/applications_model_ready.parquet.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from home_default import analysis as A  # noqa: E402
from home_default.config import DATA_PROCESSED, REPORTS, TARGET  # noqa: E402
from home_default.theme import label  # noqa: E402

# --- Dashboard palette & type, sampled from the reference "Customer Analysis" template ---------------
FONT = '"Segoe UI", "Segoe UI Web", system-ui, sans-serif'
SURFACE = "#FFFFFF"        # card
PAGE_FROM = "#CFD2E3"      # page gradient (left)
PAGE_TO = "#F2F3F8"        # page gradient (right)
TITLE = "#262F4B"          # page title (navy)
INK = "#252423"            # section titles / body text
INK_2 = "#737576"          # secondary text, axis ticks
KPI_LABEL = "#B4BFC6"      # tile label
KPI_VALUE = "#455D6A"      # tile value (slate)
FILTER_LABEL = "#BEC9D1"
FILTER_TEXT = "#5E5F62"
FILTER_BORDER = "#EBECED"
AXIS = "#D9D9DB"           # rules / axis lines
GRID = "#EAEBEF"           # gridlines / bar tracks
TAB_ACTIVE = "#333333"
GOOD = "#3FA28A"           # delta better
BAD = "#D9605F"            # delta worse
ORANGE = "#454291"         # indigo - emphasis series (defaulted / riskier / above average)
BLUE = "#466980"           # steel blue - primary single series (repaid / safer)
MUTED = "#BAD0DD"          # light blue - context bars
LAVENDER = "#B3AAC5"
ORDINAL_BLUE = ["#BAD0DD", "#B7C2D6", "#B5B5CE", "#B3AAC5", "#9E96BC", "#8A83B3", "#7570A9", "#615DA0",
                "#534F98", "#454291"]   # light blue -> lavender -> indigo


def _rgba(hex_: str, a: float) -> str:
    h = hex_.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def plotly_template() -> go.layout.Template:
    axis = dict(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, showline=True, gridwidth=1, automargin=True,
                tickfont=dict(color=INK_2, size=11, family=FONT), title=dict(font=dict(color=INK_2, size=12, family=FONT)))
    return go.layout.Template(layout=dict(
        font=dict(family=FONT, color=INK, size=12), paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        colorway=[ORANGE, LAVENDER, MUTED, BLUE],
        title=dict(font=dict(family=FONT, size=16, color=INK, weight=600), x=0.01, xanchor="left"),
        xaxis=axis, yaxis=axis, bargap=0.35,
        legend=dict(font=dict(color=INK_2, size=11, family=FONT), orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=AXIS, font=dict(color=INK, family=FONT)),
        margin=dict(l=14, r=20, t=54, b=40),
    ))


st.set_page_config(page_title="Home Credit · Default Risk", page_icon="📊", layout="wide")
TEMPLATE = plotly_template()
CFG = {"displayModeBar": False}

COLUMNS = [
    TARGET, "NAME_CONTRACT_TYPE", "CODE_GENDER", "NAME_INCOME_TYPE", "EDUCATION", "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "ORG_GROUP", "AGE_BAND", "EMPLOYMENT_BAND", "INCOME_BAND",
    "CHILDREN", "REGION_RATING_CLIENT", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "PTI_BAND", "CTI_BAND",
    "AGE_YEARS", "YEARS_EMPLOYED", "INCOME_CAPPED", "AMT_CREDIT", "PAYMENT_TO_INCOME", "CREDIT_TO_INCOME",
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_SOURCE_MEAN", "LOAN_TO_VALUE", "CREDIT_TO_ANNUITY",
    "AMT_ANNUITY", "AMT_GOODS_PRICE", "YEARS_ID_PUBLISH", "YEARS_REGISTRATION",
    "BUREAU_LOANS", "BUREAU_ACTIVE_LOANS", "BUREAU_DEBT_RATIO", "BUREAU_EVER_LATE", "BUREAU_ANY_OVERDUE",
    "PREV_APPS", "PREV_REFUSAL_RATE", "PREV_ANY_REFUSED", "INST_LATE_RATE", "INST_UNDERPAID_RATE",
    "INST_EVER_LATE_10PCT", "POS_DPD_RATE", "CC_UTILIZATION", "HAS_BUREAU_HISTORY", "FLAG_NOT_EMPLOYED",
]

# --- Styling ------------------------------------------------------------------------------------
st.markdown(f"""
<style>
  /* Type: Segoe UI everywhere (icons keep their own font) */
  .stApp, .stApp p, .stApp div, .stApp label, .stApp input, .stApp button, .stApp li,
  .stApp td, .stApp th, .stApp h1, .stApp h2, .stApp h3 {{ font-family: {FONT} !important; }}

  /* Page: lavender gradient behind white cards */
  .stApp {{ background: linear-gradient(90deg, {PAGE_FROM} 0%, #E4E6F1 45%, {PAGE_TO} 100%); }}
  header[data-testid="stHeader"] {{ background: transparent; }}
  .block-container {{ padding-top: 1.6rem; max-width: 1400px; }}

  h1 {{ font-weight: 700; font-size: 1.75rem !important; color: {TITLE} !important; text-transform: uppercase;
        letter-spacing: .01em; margin-bottom: 0 !important; }}
  .sub {{ color: #737A88; font-size: .9rem; margin-bottom: 1rem; }}

  /* KPI cards */
  .tile {{ background: {SURFACE}; border: none; border-radius: 4px; box-shadow: 0 1px 3px rgba(38,47,75,.06);
           padding: 16px 18px; height: 100%; }}
  .tile .lbl {{ color: {KPI_LABEL}; font-size: .95rem; font-weight: 400; }}
  .tile .val {{ color: {KPI_VALUE}; font-size: 1.75rem; font-weight: 600; line-height: 1.3; }}
  .tile .note {{ color: #393A3C; font-size: .76rem; }}
  .tile .note .good {{ color: {GOOD}; }}
  .tile .note .bad {{ color: {BAD}; }}
  .tile.hero .val {{ font-size: 1.75rem; }}

  .insight {{ border-left: 3px solid {ORANGE}; padding: 8px 12px; color: {INK}; background: {SURFACE};
              border-radius: 0 4px 4px 0; margin: 4px 0 10px 0; font-size: .9rem; }}

  /* Chart, table and expander cards */
  div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"], div[data-testid="stExpander"] {{
      background: {SURFACE}; border-radius: 4px; box-shadow: 0 1px 3px rgba(38,47,75,.06); }}
  div[data-testid="stPlotlyChart"] {{ padding: 0; overflow: hidden; }}
  div[data-testid="stExpander"] details {{ border: none; }}

  /* Filters */
  [data-testid="stWidgetLabel"] p {{ color: {FILTER_LABEL} !important; font-size: .9rem; }}
  div[data-baseweb="select"] > div {{ background: {SURFACE}; border-color: {FILTER_BORDER}; border-radius: 2px; }}
  div[data-baseweb="select"] div, div[data-baseweb="select"] input {{ color: {FILTER_TEXT}; }}

  /* Tabs: dark selected toggle, grey unselected, as in the template */
  [role="tablist"] {{ gap: 2px; border-bottom: 1px solid {AXIS}; }}
  [data-testid="stTab"] {{ padding: 4px 14px !important; border-radius: 0; background: transparent; }}
  [data-testid="stTab"] p {{ font-size: .9rem; color: #737576 !important; }}
  [data-testid="stTab"][aria-selected="true"] {{ background: {TAB_ACTIVE} !important; }}
  [data-testid="stTab"][aria-selected="true"] p {{ color: #FFFFFF !important; }}
  [data-testid="stTabs"] [data-baseweb="tab-highlight"], [role="tablist"] + div[aria-hidden] {{ background: {TAB_ACTIVE}; }}
</style>""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading applications ...")
def load() -> pd.DataFrame:
    path = DATA_PROCESSED / "applications_model_ready.parquet"
    if not path.exists():
        st.error("Processed data not found. Run `python run_pipeline.py` from the project root first.")
        st.stop()
    return pd.read_parquet(path, columns=COLUMNS)


@st.cache_data
def load_table(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS / "tables" / f"{name}.csv")


def tile(col, lbl: str, val: str, note: str = "", hero: bool = False) -> None:
    col.markdown(f'<div class="tile{" hero" if hero else ""}"><div class="lbl">{lbl}</div>'
                 f'<div class="val">{val}</div><div class="note">{note}</div></div>', unsafe_allow_html=True)


def insight(text: str) -> None:
    st.markdown(f'<div class="insight">{text}</div>', unsafe_allow_html=True)


def fig_layout(fig: go.Figure, title: str, height: int = 420, **kw) -> go.Figure:
    fig.update_layout(template=TEMPLATE, title=title, height=height, **kw)
    return fig


def table_view(df: pd.DataFrame, key: str) -> None:
    with st.expander("Table view"):
        st.dataframe(df, width="stretch", hide_index=True, key=key)


def segment_chart(d: pd.DataFrame, col: str, base: float, sort: bool = True) -> go.Figure:
    g = A.default_rate_by(d, col, min_n=100)
    g["segment"] = g["segment"].astype(str)
    if sort:
        g = g.sort_values("default_rate")
    else:
        g = g.iloc[::-1]
    colors = [ORANGE if r > base * 1.1 else MUTED for r in g.default_rate]
    fig = go.Figure(go.Bar(
        x=g.default_rate, y=g.segment, orientation="h", marker=dict(color=colors, cornerradius=4),
        error_x=dict(type="data", symmetric=False, array=g.ci_high - g.default_rate,
                     arrayminus=g.default_rate - g.ci_low, color=INK_2, thickness=1, width=0),
        customdata=np.c_[g.applicants, g.share_of_applicants, g.lift],
        hovertemplate="<b>%{y}</b><br>Default rate %{x:.1%}<br>Applicants %{customdata[0]:,}"
                      "<br>Share %{customdata[1]:.1%} · Lift %{customdata[2]:.2f}x<extra></extra>",
        width=0.6))
    fig.add_vline(x=base, line=dict(color=INK_2, width=1),
                  annotation=dict(text=f"Avg {base:.1%}", font=dict(color=INK_2, size=11)), annotation_position="top")
    fig.update_xaxes(tickformat=".0%", rangemode="tozero")
    fig.update_yaxes(showgrid=False)
    return fig_layout(fig, f"Default rate by {label(col).lower()}", height=max(320, 30 * len(g) + 110))


# --- Data & filters ---------------------------------------------------------------------------------
df_all = load()

st.markdown("<h1>Home Credit · Loan Default Risk</h1>", unsafe_allow_html=True)
st.markdown('<div class="sub">Which applicants are likely to have repayment difficulties, and how should '
            'underwriting respond? · 246,009 historical loans · Default = payment difficulties on early instalments</div>',
            unsafe_allow_html=True)

f1, f2, f3, f4, f5 = st.columns([1, 1, 1.3, 1.3, 1.4])
contract = f1.multiselect("Contract type", sorted(df_all.NAME_CONTRACT_TYPE.dropna().unique()), placeholder="All")
gender = f2.multiselect("Gender", sorted(df_all.CODE_GENDER.dropna().unique()), placeholder="All")
income_type = f3.multiselect("Income type", sorted(df_all.NAME_INCOME_TYPE.dropna().unique()), placeholder="All")
education = f4.multiselect("Education", list(df_all.EDUCATION.cat.categories), placeholder="All")
age = f5.slider("Age", 20, 70, (20, 70))

mask = df_all.AGE_YEARS.between(*age)
for col, sel in [("NAME_CONTRACT_TYPE", contract), ("CODE_GENDER", gender),
                 ("NAME_INCOME_TYPE", income_type), ("EDUCATION", education)]:
    if sel:
        mask &= df_all[col].isin(sel)
df = df_all[mask]
if len(df) < 500:
    st.warning(f"Only {len(df):,} applications match these filters - widen them for reliable rates.")
    st.stop()

base_all = df_all[TARGET].mean()
base = df[TARGET].mean()

# --- KPI row ----------------------------------------------------------------------------------------
k = st.columns([1.4, 1, 1, 1, 1])
delta = (base - base_all) * 100
tile(k[0], "Default rate", f"{base:.1%}",
     "Whole portfolio" if mask.all() else
     f'<span class="{"bad" if delta > 0 else "good"}">{delta:+.1f} pts</span> vs portfolio {base_all:.1%}', hero=True)
tile(k[1], "Applications", f"{len(df):,}", f"{len(df)/len(df_all):.0%} of portfolio")
tile(k[2], "Defaults", f"{int(df[TARGET].sum()):,}", "Clients with payment difficulties")
tile(k[3], "Median annual income", f"{df.INCOME_CAPPED.median():,.0f}", f"Median credit {df.AMT_CREDIT.median():,.0f}")
tile(k[4], "Median payment-to-income", f"{df.PAYMENT_TO_INCOME.median():.1%}", "Annual repayment ÷ income")
st.write("")

tabs = st.tabs(["Risk drivers", "Customer segments", "Trends", "Affordability", "Credit history",
                "Policy simulator", "Data quality"])

# --- 1. Risk drivers ----------------------------------------------------------------------------------
with tabs[0]:
    insight("<b>External credit scores are the strongest single signal.</b> Ranking applicants by their average "
            "external score concentrates defaults heavily in the lowest deciles.")
    c1, c2 = st.columns(2)
    bands = A.risk_bands(df)
    fig = go.Figure(go.Bar(x=bands.band, y=bands.default_rate, marker=dict(color=ORDINAL_BLUE[::-1], cornerradius=4),
                           width=0.6, customdata=np.c_[bands.applicants, bands.score_min, bands.score_max, bands.lift],
                           hovertemplate="Decile %{x}<br>Default rate %{y:.1%}<br>Applicants %{customdata[0]:,}"
                                         "<br>Score %{customdata[1]:.2f}-%{customdata[2]:.2f}<br>Lift %{customdata[3]:.2f}x<extra></extra>"))
    fig.add_hline(y=base, line=dict(color=INK_2, width=1), annotation=dict(text=f"Avg {base:.1%}", font=dict(color=INK_2)))
    fig.update_yaxes(tickformat=".0%")
    fig.update_xaxes(title="Risk decile (1 = lowest external score)", dtick=1, showgrid=False)
    c1.plotly_chart(fig_layout(fig, "Default rate by external-score decile"), width="stretch", config=CFG, theme=None)

    x = np.r_[0, bands.cum_share_applicants]
    y = np.r_[0, bands.cum_share_defaults]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=AXIS, width=1), name="Random review",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", line=dict(color=BLUE, width=2), fill="tonexty",
                             fillcolor=_rgba(LAVENDER, 0.25), marker=dict(size=8, line=dict(color=SURFACE, width=2)),
                             name="Score-ranked review",
                             hovertemplate="Review riskiest %{x:.0%} → catch %{y:.0%} of defaults<extra></extra>"))
    fig.update_xaxes(tickformat=".0%", title="Share of applicants reviewed (riskiest first)")
    fig.update_yaxes(tickformat=".0%", title="Share of defaults captured")
    c2.plotly_chart(fig_layout(fig, f"Riskiest 20% of applicants hold {y[2]:.0%} of defaults"), width="stretch", config=CFG, theme=None)
    table_view(bands.round(4), "t_bands")

    drv = A.compare_by_target(df).head(15).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=drv.separation, y=[label(f) for f in drv.feature], orientation="h", width=0.6,
        marker=dict(color=[ORANGE if a > .5 else BLUE for a in drv.auc], cornerradius=4),
        customdata=np.c_[drv.auc, drv.coverage_pct, drv.median_repaid, drv.median_default],
        hovertemplate="<b>%{y}</b><br>AUC %{customdata[0]:.3f}<br>Data for %{customdata[1]:.0f}% of applicants"
                      "<br>Median repaid %{customdata[2]:,.3f} · defaulted %{customdata[3]:,.3f}<extra></extra>"))
    fig.update_xaxes(title="Separation power |AUC − 0.5|")
    fig.update_yaxes(showgrid=False)
    fig.add_annotation(text=f"<span style='color:{ORANGE}'>■</span> higher = riskier   <span style='color:{BLUE}'>■</span> higher = safer",
                       xref="paper", yref="paper", x=1, y=0.02, showarrow=False, xanchor="right", font=dict(color=INK_2))
    st.plotly_chart(fig_layout(fig, "Which factors best separate defaulters from repayers?", height=540),
                    width="stretch", config=CFG, theme=None)
    table_view(drv.iloc[::-1].round(4), "t_drivers")

# --- 2. Segments -------------------------------------------------------------------------------------
with tabs[1]:
    insight("Highlighted (indigo) segments default at least 10% more often than the filtered average. Error bars are 95% confidence "
            "intervals - wide bars mean small groups, so treat them with caution.")
    seg_opts = {label(c): c for c in A.SEGMENTS}
    c1, c2 = st.columns(2)
    left = c1.selectbox("Segment by", list(seg_opts), index=list(seg_opts).index("Occupation"))
    right = c2.selectbox("Compare with", list(seg_opts), index=list(seg_opts).index("Education"))
    ordered = {"AGE_BAND", "EMPLOYMENT_BAND", "INCOME_BAND", "CHILDREN", "REGION_RATING_CLIENT"}
    for col_ui, name in [(c1, left), (c2, right)]:
        col = seg_opts[name]
        col_ui.plotly_chart(segment_chart(df, col, base, sort=col not in ordered), width="stretch", config=CFG, theme=None)
    tests = A.segment_tests(df)
    tests["variable"] = tests["variable"].map(label)
    st.markdown("**How strongly does each segment variable relate to default?** (chi-square test, Cramér's V effect size)")
    st.dataframe(tests[["variable", "n_groups", "cramers_v", "min_rate", "max_rate", "spread_pts", "p_value"]]
                 .style.format({"cramers_v": "{:.3f}", "min_rate": "{:.1%}", "max_rate": "{:.1%}",
                                "spread_pts": "{:.1f}", "p_value": "{:.1e}"}),
                 width="stretch", hide_index=True)

# --- 3. Trends ----------------------------------------------------------------------------------------
with tabs[2]:
    insight("Risk falls steadily with age and with time in the current job - young applicants in new jobs are the "
            "highest-risk demographic. Dates are relative, so trends are measured along age, tenure and time-before-application.")
    c1, c2 = st.columns(2)
    for col_ui, var, bins, xt in [
        (c1, "AGE_YEARS", np.arange(20, 71, 2), "Age (years)"),
        (c2, "YEARS_EMPLOYED", [0, .5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40], "Years in current job"),
    ]:
        t = A.rate_trend(df, var, bins)
        t = t[t.applicants >= 100]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=np.r_[t.mid, t.mid[::-1]], y=np.r_[t.ci_high, t.ci_low[::-1]], fill="toself",
                                 fillcolor=_rgba(LAVENDER, 0.30), line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=t.mid, y=t.default_rate, mode="lines", line=dict(color=BLUE, width=2), showlegend=False,
                                 customdata=t.applicants,
                                 hovertemplate=xt + " %{x:.1f}<br>Default rate %{y:.1%}<br>n = %{customdata:,}<extra></extra>"))
        fig.update_yaxes(tickformat=".0%", rangemode="tozero")
        fig.update_xaxes(title=xt)
        fig.update_layout(hovermode="x")
        col_ui.plotly_chart(fig_layout(fig, f"Default rate by {xt.lower()}"), width="stretch", config=CFG, theme=None)

    pt = load_table("step4_trend_prev_applications")
    c1, c2 = st.columns(2)
    fig = go.Figure(go.Bar(x=pt.YEARS_BEFORE, y=pt.applications, marker=dict(color=BLUE, cornerradius=4), width=0.6,
                           hovertemplate="%{x} years before<br>%{y:,} prior applications<extra></extra>"))
    fig.update_xaxes(autorange="reversed", title="Years before current application", dtick=1, showgrid=False)
    c1.plotly_chart(fig_layout(fig, "Prior Home Credit applications (all applicants)"), width="stretch", config=CFG, theme=None)
    fig = go.Figure(go.Scatter(x=pt.YEARS_BEFORE, y=pt.refusal_rate, mode="lines+markers", line=dict(color=BLUE, width=2),
                               marker=dict(size=8, line=dict(color=SURFACE, width=2)),
                               hovertemplate="%{x} years before<br>Refusal rate %{y:.1%}<extra></extra>"))
    fig.update_xaxes(autorange="reversed", title="Years before current application", dtick=1)
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    c2.plotly_chart(fig_layout(fig, "Refusal rate of those prior applications"), width="stretch", config=CFG, theme=None)

# --- 4. Affordability ----------------------------------------------------------------------------------
with tabs[3]:
    insight("Affordability ratios matter less than expected: default peaks for mid-range burdens (25-30% of income, "
            "3-4x income) rather than the highest - likely because large loans go to applicants already screened harder.")
    c1, c2 = st.columns(2)
    for col_ui, col, xt in [(c1, "PTI_BAND", "Annual repayment as % of income"),
                            (c2, "CTI_BAND", "Loan as multiple of annual income")]:
        g = A.default_rate_by(df, col, min_n=100)
        g["segment"] = g.segment.astype(str)
        fig = go.Figure(go.Bar(x=g.segment, y=g.default_rate, marker=dict(color=BLUE, cornerradius=4), width=0.55,
                               error_y=dict(type="data", symmetric=False, array=g.ci_high - g.default_rate,
                                            arrayminus=g.default_rate - g.ci_low, color=INK_2, thickness=1, width=0),
                               customdata=np.c_[g.applicants, g.share_of_applicants],
                               hovertemplate="%{x}<br>Default rate %{y:.1%}<br>Applicants %{customdata[0]:,} "
                                             "(%{customdata[1]:.0%})<extra></extra>"))
        fig.add_hline(y=base, line=dict(color=INK_2, width=1), annotation=dict(text=f"Avg {base:.1%}", font=dict(color=INK_2)))
        fig.update_yaxes(tickformat=".0%")
        fig.update_xaxes(title=xt, showgrid=False)
        col_ui.plotly_chart(fig_layout(fig, f"Default rate by {xt.lower()}"), width="stretch", config=CFG, theme=None)

    metric = st.radio("Distribution of", ["Payment-to-income", "Credit-to-income", "External score (average)"], horizontal=True)
    col = {"Payment-to-income": "PAYMENT_TO_INCOME", "Credit-to-income": "CREDIT_TO_INCOME",
           "External score (average)": "EXT_SOURCE_MEAN"}[metric]
    hi = df[col].quantile(0.99)
    fig = go.Figure()
    for tgt, color, name in [(0, BLUE, "Repaid"), (1, ORANGE, "Defaulted")]:
        s = df.loc[(df[TARGET] == tgt) & (df[col] <= hi), col]
        fig.add_trace(go.Histogram(x=s, histnorm="probability density", name=f"{name} (median {s.median():.2f})",
                                   marker=dict(color=color, line=dict(color=SURFACE, width=1)), opacity=0.55,
                                   nbinsx=60, hovertemplate=f"{name}<br>%{{x}}<extra></extra>"))
    fig.update_layout(barmode="overlay")
    fig.update_yaxes(showticklabels=False, title="Density")
    fig.update_xaxes(title=metric)
    st.plotly_chart(fig_layout(fig, f"{metric}: repaid vs defaulted applicants (≤ 99th percentile)"),
                    width="stretch", config=CFG, theme=None)

# --- 5. Credit history -------------------------------------------------------------------------------------
with tabs[4]:
    insight("Past behaviour predicts future behaviour: <b>currently overdue bureau debt doubles risk</b>; frequent late "
            "instalments, prior refusals and past bureau delinquency each add roughly 1.4-1.5x.")
    h = A.history_flag_effects(df).iloc[::-1]
    fig = go.Figure()
    for i, r in enumerate(h.itertuples()):
        fig.add_trace(go.Scatter(x=[r.rate_without, r.rate_with], y=[r.signal] * 2, mode="lines",
                                 line=dict(color=AXIS, width=2), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=h.rate_without, y=h.signal, mode="markers", name="Signal absent",
                             marker=dict(size=12, color=BLUE, line=dict(color=SURFACE, width=2)),
                             hovertemplate="%{y}<br>Without: %{x:.1%}<extra></extra>"))
    fig.add_trace(go.Scatter(x=h.rate_with, y=h.signal, mode="markers", name="Signal present",
                             marker=dict(size=12, color=ORANGE, line=dict(color=SURFACE, width=2)),
                             customdata=np.c_[h.relative_risk, h.n_with],
                             hovertemplate="%{y}<br>With: %{x:.1%}<br>Relative risk %{customdata[0]:.2f}x"
                                           "<br>n = %{customdata[1]:,}<extra></extra>"))
    fig.add_vline(x=base, line=dict(color=INK_2, width=1), annotation=dict(text=f"Avg {base:.1%}", font=dict(color=INK_2)))
    fig.update_xaxes(tickformat=".0%", rangemode="tozero", title="Default rate")
    fig.update_yaxes(showgrid=False)
    st.plotly_chart(fig_layout(fig, "Default rate with vs without each credit-history signal", height=430),
                    width="stretch", config=CFG, theme=None)
    table_view(h.iloc[::-1].round(4), "t_hist")
    st.caption("Instalment features cover only ~59% of applicants because installments_payments.csv is truncated in "
               "this copy of the data.")

# --- 6. Policy simulator --------------------------------------------------------------------------------
with tabs[5]:
    insight("<b>Decision tool.</b> Choose what share of the riskiest applicants (lowest external score) to send to "
            "manual review or decline, and see the trade-off between defaults avoided and good customers affected.")
    s = df[["EXT_SOURCE_MEAN", TARGET]].dropna().sort_values("EXT_SOURCE_MEAN")
    c1, c2 = st.columns([1, 2.2])
    cut = c1.slider("Review / decline the riskiest", 0, 50, 20, step=1, format="%d%%") / 100
    n_cut = int(len(s) * cut)
    flagged, kept = s.iloc[:n_cut], s.iloc[n_cut:]
    caught = flagged[TARGET].sum() / s[TARGET].sum() if n_cut else 0.0
    good_flagged = (flagged[TARGET] == 0).sum()
    new_rate = kept[TARGET].mean()
    tile(c1, "Defaults caught", f"{caught:.0%}", f"{int(flagged[TARGET].sum()):,} of {int(s[TARGET].sum()):,} defaults")
    c1.write("")
    tile(c1, "Default rate of approved book", f"{new_rate:.1%}", f"from {s[TARGET].mean():.1%} today")
    c1.write("")
    tile(c1, "Good customers sent to review", f"{good_flagged:,}",
         f"{good_flagged / max(n_cut, 1):.0%} of flagged applicants would have repaid")

    grid = np.linspace(0, 0.5, 51)
    tot = s[TARGET].sum()
    cum = s[TARGET].cumsum().values
    caught_curve = [cum[int(len(s) * g) - 1] / tot if g > 0 else 0 for g in grid]
    rate_curve = [s[TARGET].iloc[int(len(s) * g):].mean() for g in grid]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=grid, y=caught_curve, mode="lines", line=dict(color=BLUE, width=2),
                             name="Share of defaults caught",
                             hovertemplate="Review %{x:.0%} → catch %{y:.0%}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[cut], y=[caught], mode="markers", marker=dict(size=12, color=BLUE, line=dict(color=SURFACE, width=2)),
                             showlegend=False, hoverinfo="skip"))
    fig.add_vline(x=cut, line=dict(color=INK_2, width=1))
    fig.update_xaxes(tickformat=".0%", title="Share of applicants reviewed")
    fig.update_yaxes(tickformat=".0%", title="Defaults caught", rangemode="tozero")
    c2.plotly_chart(fig_layout(fig, "Defaults caught as the review threshold rises", height=300), width="stretch", config=CFG, theme=None)
    fig = go.Figure(go.Scatter(x=grid, y=rate_curve, mode="lines", line=dict(color=BLUE, width=2),
                               hovertemplate="Review %{x:.0%} → approved-book default rate %{y:.2%}<extra></extra>"))
    fig.add_vline(x=cut, line=dict(color=INK_2, width=1))
    fig.update_xaxes(tickformat=".0%", title="Share of applicants reviewed")
    fig.update_yaxes(tickformat=".1%", title="Default rate", rangemode="tozero")
    c2.plotly_chart(fig_layout(fig, "Default rate of the remaining approved applicants", height=300), width="stretch", config=CFG, theme=None)

    st.markdown("**Proposed four-tier policy** (external-score deciles: 1 → decline/senior review, 2-3 → manual review, "
                "4-6 → approve with conditions, 7-10 → auto-approve)")
    pol = A.policy_summary(A.risk_bands(df))
    st.dataframe(pol.style.format({"share_of_applicants": "{:.0%}", "default_rate": "{:.1%}",
                                   "share_of_defaults": "{:.0%}", "applicants": "{:,}", "defaults": "{:,}"}),
                 width="stretch", hide_index=True)

# --- 7. Data quality ---------------------------------------------------------------------------------------
with tabs[6]:
    insight("<b>Data quality and governance.</b> All cleaning steps are fully documented and auditable, "
            "and the original source data remains unaltered.")
    c1, c2 = st.columns([1.2, 1])
    miss = load_table("step3_missing_before").head(20).iloc[::-1]
    fig = go.Figure(go.Bar(x=miss.pct_missing / 100, y=miss.column, orientation="h", width=0.6,
                           marker=dict(color=BLUE, cornerradius=4),
                           hovertemplate="%{y}<br>%{x:.1%} missing<extra></extra>"))
    fig.update_xaxes(tickformat=".0%", range=[0, 1])
    fig.update_yaxes(showgrid=False, tickfont=dict(size=10))
    c1.plotly_chart(fig_layout(fig, "Top 20 columns by missing values (raw data)", height=560), width="stretch", config=CFG, theme=None)
    prof = load_table("step2_table_profile")
    c2.markdown("**Source tables**")
    c2.dataframe(prof[["table", "rows", "columns", "applicants_covered", "pct_cells_missing"]]
                 .style.format({"rows": "{:,}", "applicants_covered": "{:,.0f}", "pct_cells_missing": "{:.1f}%"}),
                 width="stretch", hide_index=True)
    st.markdown("**Cleaning log**")
    st.dataframe(load_table("step3_cleaning_log"), width="stretch", hide_index=True)
    lim = (ROOT / "docs" / "known_limitations.md").read_text(encoding="utf-8")
    with st.expander("Known limitations of the data"):
        st.markdown(lim)
