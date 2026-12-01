"""One visual system shared by static report charts (matplotlib) and the dashboard (Plotly).

Palette = the validated reference palette (categorical slots 1-2, blue ordinal ramp,
blue<->red diverging with gray midpoint). Text always uses ink tokens, never series colors.
"""
SURFACE = "#ffffff"
PAGE = "#f9f9f9"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
MUTED = "#c9c9c9"          # de-emphasis gray for "context" marks

BLUE = "#257de0"           # slot 1 — Repaid / primary single series
ORANGE = "#f47230"         # slot 2 — Default / emphasis (above-average risk)
RED = "#dc3c3d"            # diverging pole (positive correlation with default)

ORDINAL_BLUE = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0",
                "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
DIVERGING = ["#1757ac", "#519ced", "#b6d5f8", "#efefef", "#f6b8b8", "#ec6a6b", "#b52a2b"]

FONT = "Segoe UI"

LABELS = {
    "EXT_SOURCE_MEAN": "External score (average)", "EXT_SOURCE_1": "External score 1",
    "EXT_SOURCE_2": "External score 2", "EXT_SOURCE_3": "External score 3",
    "CC_UTILIZATION": "Credit-card utilisation", "AGE_YEARS": "Age",
    "YEARS_EMPLOYED": "Years employed", "BUREAU_DEBT_RATIO": "Bureau debt / credit",
    "LOAN_TO_VALUE": "Loan-to-value", "INST_LATE_RATE": "Share of instalments paid late",
    "BUREAU_ACTIVE_LOANS": "Active bureau loans", "PREV_REFUSAL_RATE": "Prior refusal rate",
    "INST_UNDERPAID_RATE": "Share of instalments underpaid", "YEARS_ID_PUBLISH": "Years since ID change",
    "REGION_RATING_CLIENT": "Region rating", "YEARS_REGISTRATION": "Years since registration",
    "BUREAU_EVER_LATE": "Ever late on bureau credit", "CREDIT_TO_ANNUITY": "Credit / annuity",
    "AMT_GOODS_PRICE": "Goods price", "POS_DPD_RATE": "POS months past due",
    "PAYMENT_TO_INCOME": "Payment-to-income", "AMT_CREDIT": "Credit amount",
    "INCOME_CAPPED": "Income", "PREV_APPS": "Prior applications", "BUREAU_LOANS": "Bureau loans",
    "CREDIT_TO_INCOME": "Credit-to-income", "AMT_ANNUITY": "Annuity", "TARGET": "DEFAULT (target)",
    "NAME_INCOME_TYPE": "Income type", "EDUCATION": "Education", "OCCUPATION_TYPE": "Occupation",
    "NAME_FAMILY_STATUS": "Family status", "NAME_HOUSING_TYPE": "Housing", "AGE_BAND": "Age band",
    "EMPLOYMENT_BAND": "Employment length", "INCOME_BAND": "Income quintile", "ORG_GROUP": "Employer type",
    "CODE_GENDER": "Gender", "NAME_CONTRACT_TYPE": "Contract type", "CHILDREN": "Children",
    "REGION_RATING_CLIENT_W_CITY": "Region rating (city)", "FLAG_OWN_CAR": "Owns car",
    "FLAG_OWN_REALTY": "Owns property",
}


def label(col: str) -> str:
    return LABELS.get(col, col.replace("_", " ").capitalize())


def plotly_template():
    import plotly.graph_objects as go
    axis = dict(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, tickfont=dict(color=INK_2, size=12),
                title=dict(font=dict(color=INK_2, size=12)), showline=True, gridwidth=1)
    return go.layout.Template(layout=dict(
        font=dict(family=f"{FONT}, system-ui, sans-serif", color=INK, size=13),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, colorway=[BLUE, ORANGE],
        title=dict(font=dict(size=15, color=INK), x=0, xanchor="left"),
        xaxis=axis, yaxis=axis, bargap=0.35,
        legend=dict(font=dict(color=INK_2, size=12), orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=AXIS, font=dict(color=INK, family=FONT)),
        margin=dict(l=10, r=20, t=50, b=10),
    ))
