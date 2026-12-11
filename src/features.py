import pandas as pd

TARGET = "DEFAULT_NEXT_MONTH"
DROP_COLS = ["ID", TARGET]

def engineer_features(df):
    out = df.copy()
    # Aggregate recent repayment status and payment/bill behaviour.
    pay_cols = [c for c in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"] if c in out]
    bill_cols = [c for c in ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"] if c in out]
    pay_amt_cols = [c for c in ["PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"] if c in out]
    if pay_cols:
        out["AVG_REPAY_STATUS"] = out[pay_cols].mean(axis=1)
        out["MAX_REPAY_DELAY"] = out[pay_cols].max(axis=1)
        out["DELAYED_MONTHS"] = (out[pay_cols] > 0).sum(axis=1)
    if bill_cols:
        out["AVG_BILL_AMOUNT"] = out[bill_cols].mean(axis=1)
        out["BILL_AMOUNT_SPREAD"] = out[bill_cols].max(axis=1) - out[bill_cols].min(axis=1)
    if pay_amt_cols:
        out["TOTAL_RECENT_PAYMENTS"] = out[pay_amt_cols].sum(axis=1)
    if "LIMIT_BAL" in out and "AVG_BILL_AMOUNT" in out:
        out["AVG_BILL_TO_LIMIT_RATIO"] = out["AVG_BILL_AMOUNT"] / out["LIMIT_BAL"].replace(0, pd.NA)
        out["AVG_BILL_TO_LIMIT_RATIO"] = out["AVG_BILL_TO_LIMIT_RATIO"].fillna(0).clip(0, 20)
    return out.drop(columns=[c for c in DROP_COLS if c in out], errors="ignore")
