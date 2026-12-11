import pandas as pd
from src.features import engineer_features

def test_feature_engineering_creates_expected_columns():
    df = pd.DataFrame({
        "ID": [1], "DEFAULT_NEXT_MONTH": [0], "LIMIT_BAL": [100000],
        "PAY_0": [0], "PAY_2": [1], "PAY_3": [0],
        "BILL_AMT1": [1000], "BILL_AMT2": [2000],
        "PAY_AMT1": [500], "PAY_AMT2": [600]
    })
    out = engineer_features(df)
    assert "AVG_REPAY_STATUS" in out.columns
    assert "AVG_BILL_TO_LIMIT_RATIO" in out.columns
    assert "DEFAULT_NEXT_MONTH" not in out.columns
