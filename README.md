# Home Credit: Loan Default Risk Analysis

An end-to-end data analytics project. It finds which loan applicants are likely to run into repayment difficulties, and turns the findings into an approval policy and an interactive dashboard.

**Headline results:** if we rank applicants by external credit score, the riskiest 20% account for **46% of all defaults**. A four-tier policy fast-tracks **40% of applicants at a 3.2% default rate**, against an 8.1% portfolio average. → [Findings & recommendations](reports/findings.md)

![Risk deciles](reports/figures/11_risk_deciles_capture.png)

→ Jump to the [interactive dashboard](#interactive-dashboard) screenshots.

## The five analytics steps

| Step | Where | What |
|---|---|---|
| 1. Define the business problem | [notebooks/01](notebooks/01_business_problem.ipynb) | Stakeholder, decision, why it matters, success criteria, business questions |
| 2. Understand the data | [notebooks/02](notebooks/02_data_understanding.ipynb) · [docs/](docs/) | Source, rows/columns, time period, unit of observation, data dictionary, limitations |
| 3. Clean the data | [notebooks/03](notebooks/03_data_cleaning.ipynb) · [cleaning.py](src/home_default/cleaning.py) | Missing values, duplicates, invalid values, types, outliers, inconsistent categories, with a full cleaning log |
| 4. Explore the data | [notebooks/04](notebooks/04_exploratory_analysis.ipynb) · [analysis.py](src/home_default/analysis.py) | Descriptive stats, group comparisons (chi-square, Cramér's V), trends, distributions, Spearman correlation, risk bands |
| 5. Visualise the findings | [notebooks/05](notebooks/05_visualization_and_insights.ipynb) · [charts.py](src/home_default/charts.py) · [dashboard](dashboard/app.py) | 15 report charts, each answering one business question, plus an interactive Streamlit dashboard |

## Project structure

```
Home-Default/
├── data/
│   ├── raw/                 # 8 original CSVs (not in git)
│   ├── interim/             # Parquet cache of raw tables (auto-generated)
│   └── processed/           # Cleaned + enriched analysis dataset
├── notebooks/               # 01-05: one notebook per analytics step (executed, with outputs)
├── src/home_default/        # Reusable Python package
│   ├── config.py            #   paths and constants
│   ├── data_loader.py       #   CSV -> Parquet loading, dtype optimisation
│   ├── profiling.py         #   Step 2: table profiles, data dictionary, limitations
│   ├── cleaning.py          #   Step 3: logged cleaning rules
│   ├── features.py          #   ratios, segments, credit-history aggregates
│   ├── analysis.py          #   Step 4: statistics, tests, risk bands, policy tiers
│   ├── charts.py            #   Step 5: static report charts (matplotlib)
│   ├── theme.py             #   shared colour palette for charts and dashboard
│   └── pipeline.py          #   runs Steps 2-5 end to end
├── dashboard/app.py         # Streamlit + Plotly interactive dashboard
├── reports/
│   ├── findings.md          # Executive summary and recommendations
│   ├── key_metrics.json
│   ├── figures/             # PNG charts
│   └── tables/              # CSV outputs of every analysis step
├── docs/                    # Data dictionary, known limitations
│   └── images/dashboard/    #   dashboard screenshots used in this README
├── run_pipeline.py          # One command to reproduce everything
└── requirements.txt
```

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

# Put the 8 Home Credit CSV files in data/raw/, then:
python run_pipeline.py          # ~1 min: profile -> clean -> features -> analysis -> charts
streamlit run dashboard/app.py  # interactive dashboard at http://localhost:8502
```

The data is the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk/data) dataset (≈2 GB, excluded from git).

> **Windows note:** `pandas` is pinned to 2.2.3. Smart App Control blocked the native DLLs of the newest pandas release on the development machine.

## Interactive dashboard

The Streamlit and Plotly dashboard lets credit-risk teams work through the analysis themselves. One row of filters at the top controls every view: contract type, gender, income type, education and age. Every chart has a table view, and hovering shows exact values.

### Portfolio overview
![Dashboard header with portfolio filters and KPI cards](docs/images/dashboard/00_header_kpis.png)
*The portfolio at a glance. Headline KPIs show the default rate, application and default volumes, median income and repayment burden. They recalculate as filters are applied, and show the change against the whole portfolio.*

### 1 · Risk drivers
![Risk drivers tab: default rate by external-score decile, default-capture curve and driver ranking](docs/images/dashboard/01_risk_drivers.png)
*Where risk concentrates. Applicants are ranked by external credit score. The default rate falls from 22.8% in the riskiest decile to 2.0% in the safest, and the riskiest 20% account for 46% of all defaults. The ranking below shows which factors best separate defaulters from repayers.*

### 2 · Customer segments
![Customer segments tab: default rate by occupation and education with confidence intervals](docs/images/dashboard/02_customer_segments.png)
*Who defaults more than average. Compare any two customer dimensions side by side. Highlighted segments sit at least 10% above the average, and error bars show 95% confidence intervals. The chi-square table below measures how strongly each variable relates to default.*

### 3 · Trends
![Trends tab: default rate by age and job tenure, and prior applications over time](docs/images/dashboard/03_trends.png)
*How risk changes over the customer life cycle. Default risk falls steadily with age and with time in the current job. Applicants also borrow more, and are refused more often, in the two years before they apply.*

### 4 · Affordability
![Affordability tab: default rate by payment-to-income and loan-to-income bands, with distributions](docs/images/dashboard/04_affordability.png)
*Testing the affordability assumption. Repayment-to-income and loan-to-income ratios move default risk only modestly, and risk peaks in the middle of the range. Distributions compare repaid and defaulted applicants directly.*

### 5 · Credit history
![Credit history tab: default rate with and without each credit-history warning sign](docs/images/dashboard/05_credit_history.png)
*Past behaviour as an early warning. Overdue debt elsewhere today doubles default risk. Frequent late instalments, an earlier refusal and past bureau delinquency each add about 1.4–1.5×.*

### 6 · Policy simulator
![Policy simulator tab: review threshold slider with defaults caught and resulting default rate](docs/images/dashboard/06_policy_simulator.png)
*A decision tool for underwriting. Choose what share of the riskiest applicants to review or decline. The simulator shows the trade-off: defaults caught, the default rate of the approved book, and how many good customers would be affected. Underneath it sits the proposed four-tier approval policy.*

### 7 · Data quality
![Data quality tab: missing values, source tables and cleaning log](docs/images/dashboard/07_data_quality.png)
*Transparency and auditability. This tab profiles missing values, summarises the eight source tables and lists every cleaning decision, so each figure in the dashboard can be traced back to the data.*
