"""Domain-informed feature engineering for the UCI credit default data."""
import numpy as np

TARGET = "DEFAULT_NEXT_MONTH"
DROP_COLS = ["ID", TARGET]
CATEGORICAL = ["SEX", "EDUCATION", "MARRIAGE"]
SENSITIVE = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]


def engineer_features(df, add_ratios=True):
    out = df.copy()
    # Undocumented category codes are merged into the documented "other" group.
    if "EDUCATION" in out:
        out["EDUCATION"] = out["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    if "MARRIAGE" in out:
        out["MARRIAGE"] = out["MARRIAGE"].replace({0: 3})
    pay = [c for c in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"] if c in out]
    bill = [f"BILL_AMT{i}" for i in range(1, 7) if f"BILL_AMT{i}" in out]
    paid = [f"PAY_AMT{i}" for i in range(1, 7) if f"PAY_AMT{i}" in out]
    if add_ratios:
        if pay:
            out["AVG_REPAY_STATUS"] = out[pay].mean(axis=1)
            out["MAX_REPAY_DELAY"] = out[pay].max(axis=1)
            out["DELAYED_MONTHS"] = (out[pay] > 0).sum(axis=1)
        if bill:
            out["AVG_BILL_AMOUNT"] = out[bill].mean(axis=1)
            out["BILL_AMOUNT_SPREAD"] = out[bill].max(axis=1) - out[bill].min(axis=1)
        if paid:
            out["TOTAL_RECENT_PAYMENTS"] = out[paid].sum(axis=1)
        limit = out["LIMIT_BAL"].replace(0, np.nan)
        if bill:
            out["AVG_BILL_TO_LIMIT_RATIO"] = (out["AVG_BILL_AMOUNT"] / limit).fillna(0).clip(0, 20)
        if bill and paid:
            total_bill = out[bill].clip(lower=0).sum(axis=1).replace(0, np.nan)
            out["PAYMENT_TO_BILL_RATIO"] = (out["TOTAL_RECENT_PAYMENTS"] / total_bill).fillna(1).clip(0, 5)
    for col in CATEGORICAL:
        if col in out:
            out[col] = out[col].astype(int).astype(str).astype("category")
    return out.drop(columns=DROP_COLS, errors="ignore")
