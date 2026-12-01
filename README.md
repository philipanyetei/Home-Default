# Home Credit: Loan Default Risk Analysis

An end-to-end data analytics project. It finds which loan applicants are likely to run into repayment difficulties, and turns the findings into an approval policy and an interactive dashboard.

**Headline results:** if we rank applicants by external credit score, the riskiest 20% account for **46% of all defaults**. A four-tier policy fast-tracks **40% of applicants at a 3.2% default rate**, against an 8.1% portfolio average. → [Findings & recommendations](reports/findings.md)

![Risk deciles](reports/figures/11_risk_deciles_capture.png)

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
streamlit run dashboard/app.py  # interactive dashboard at http://localhost:8501
```

The data is the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk/data) dataset (≈2 GB, excluded from git).

> **Windows note:** `pandas` is pinned to 2.2.3. Smart App Control blocked the native DLLs of the newest pandas release on the development machine.

## Dashboard

The dashboard has one filter row (contract type, gender, income type, education, age) that controls every view. It has seven tabs:

- **Risk drivers:** default rate by score decile, a default-capture curve, and a ranking of which factors best separate defaulters from repayers
- **Customer segments:** default rates by any two segment variables, with 95% confidence intervals and chi-square effect sizes
- **Trends:** risk by age and job tenure, and prior applications over time
- **Affordability:** default rate by payment-to-income and loan-to-income band, with distributions for repaid vs defaulted applicants
- **Credit history:** default rate with and without each history warning sign
- **Policy simulator:** pick a review cut-off and see defaults caught, the new default rate, and how many good customers would be affected
- **Data quality:** missing values, source tables, the cleaning log, and known limitations

Every chart has a table view, and hover shows exact values.
