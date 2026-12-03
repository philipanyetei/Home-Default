# Known limitations

- application_train has 246,009 rows - a subset of the 307,511 in the original Kaggle release; results describe this sample.
- installments_payments.csv is truncated (last line cut mid-row; 7,744,757 rows vs ~13.6M originally). Payment-behaviour features cover only 180,733.0 applicants.
- There are no calendar dates - every time field is relative to the application date, so trends are measured as 'time before application', not by calendar month/year.
- TARGET is a proxy for default (payment difficulties on early instalments), not a full loss outcome.
- Only approved loans are observed (selection bias): rejected applicants' outcomes are unknown.
- EXT_SOURCE scores are anonymised third-party scores; their construction is unknown.
- 41 application columns are >50% missing (mostly building/housing statistics).
