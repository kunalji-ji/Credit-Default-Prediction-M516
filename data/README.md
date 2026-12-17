# Dataset

`credit_card_clients.xls` is the UCI "Default of Credit Card Clients" dataset (Yeh and Lien, 2009): 30,000 credit-card customers in Taiwan, 23 predictors and the target `default payment next month` (22.12% defaulters). It is an Excel workbook, so GitHub cannot preview it.

- Source page: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- Direct download: https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip
- DOI: 10.24432/C55S3H

Columns: `LIMIT_BAL` (credit limit, NT$), `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`, `PAY_0`, `PAY_2`-`PAY_6` (repayment status, -2 to 8), `BILL_AMT1`-`BILL_AMT6` (bill amounts) and `PAY_AMT1`-`PAY_AMT6` (payments).

`src/data.py` loads this file and downloads it from UCI if it is missing. The audit (no missing values, no duplicates, undocumented codes in EDUCATION and MARRIAGE) is in `reports/generated/dataset_audit.json`.
