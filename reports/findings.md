# Home Credit loan default risk: findings and recommendations

**For:** Head of Credit Risk and the underwriting team
**Data:** 246,009 historical Home Credit loans plus 8 years of applicant credit history (bureau, earlier Home Credit loans, payments)
**Outcome measured:** *default*, meaning the client had payment difficulties on early instalments (8.1% of loans)

---

## The answer in brief

1. **External credit scores are by far the strongest predictor.** If we rank applicants by their average external score, the riskiest 10% default at **22.8%**, and the safest 10% at **2.0%**. That is an 11x difference.
2. **Ranking concentrates defaults.** The riskiest **20%** of applicants account for **46%** of all defaults. Sending that group to manual review would focus review effort where the losses are.
3. **Past behaviour adds a second layer.** Overdue debt elsewhere today **doubles** risk (15.3% vs 7.6%). Frequent late instalments, an earlier refusal by Home Credit, and past bureau delinquency each raise risk by about **1.4–1.5x**.
4. **Demographics matter, but only weakly.** Young applicants, people in their first two years of a job, low-skill occupations, renters and people with lower education default more. Every one of these effects is small (Cramér's V < 0.1), so none of them works as a reliable approval rule on its own.
5. **Affordability ratios are weak signals.** Loan-to-income and payment-to-income barely separate defaulters from repayers, and risk peaks in the *middle* of the range. This suggests large loans are already screened harder.

## Recommended approval policy

The policy uses external-score deciles. Rate = default rate in this sample.

| Tier | Applicants | Default rate | Share of all defaults | Action |
|---|---|---|---|---|
| Decline / senior review (decile 1) | 10% | 22.8% | 28% | Decline, or approve only with collateral or a guarantor |
| Manual review (deciles 2–3) | 20% | 12.5% | 31% | Underwriter review, using the history signals below |
| Approve with conditions (deciles 4–6) | 30% | 6.7% | 25% | Approve with an amount cap or risk-based pricing |
| Auto-approve (deciles 7–10) | 40% | 3.2% | 16% | Fast-track |

Inside the review tiers, these red flags should escalate an applicant: **currently overdue on a bureau credit**, **≥10% of past instalments paid late**, **refused by Home Credit before**, and **no bureau record combined with a low score**.

## Did we meet the success criteria?

| Criterion (set in Step 1) | Result | Met |
|---|---|---|
| Riskiest 20% hold ≥ 40% of defaults | 46% | ✅ |
| A fast-track group of ≥ 40% of applicants… | 40% | ✅ |
| …with a default rate below half the average (4.0%) | 3.2% | ✅ |

## Caveats

- **Selection bias:** we only see the outcome for loans that were approved. Rejected applicants might have behaved differently.
- **Truncated payment data:** the instalment file in this copy is cut off, so payment-behaviour findings cover only 59% of applicants.
- **Black-box scores:** the external scores are anonymised third-party scores. Their construction and stability over time need checking with the provider.
- **No calendar dates:** "trends" are measured along age, job tenure and time before application, not by calendar period.
- **Descriptive, not causal:** for example, pensioners default less, but that does not mean retirement causes repayment.

## Next steps

1. Build a scorecard (e.g. logistic regression or gradient boosting) that combines external scores, history signals and tenure, and validate it out-of-time.
2. Turn the tiers into money: use loan amounts and loss-given-default to estimate the profit and loss of each cut-off.
3. Pilot the manual-review tier and track approval rate, default rate and customer outcomes.

*Figures: `reports/figures/` · Tables: `reports/tables/` · Interactive: `streamlit run dashboard/app.py`*
