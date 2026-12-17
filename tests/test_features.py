import pandas as pd
from src.features import engineer_features, CATEGORICAL


def sample():
    return pd.DataFrame({
        "ID": [1, 2], "DEFAULT_NEXT_MONTH": [0, 1], "LIMIT_BAL": [100000, 0], "SEX": [1, 2],
        "EDUCATION": [5, 2], "MARRIAGE": [0, 1], "AGE": [30, 40],
        "PAY_0": [0, 2], "PAY_2": [1, 2], "PAY_3": [0, 2], "PAY_4": [0, 2], "PAY_5": [0, 2], "PAY_6": [0, 2],
        **{f"BILL_AMT{i}": [1000 * i, 500] for i in range(1, 7)},
        **{f"PAY_AMT{i}": [500, 0] for i in range(1, 7)}})


def test_engineered_columns_and_no_target_leak():
    out = engineer_features(sample())
    assert {"AVG_REPAY_STATUS", "DELAYED_MONTHS", "PAYMENT_TO_BILL_RATIO"} <= set(out.columns)
    assert "DEFAULT_NEXT_MONTH" not in out.columns and "ID" not in out.columns


def test_undocumented_codes_merged_and_categorical():
    out = engineer_features(sample())
    assert set(out["EDUCATION"].astype(str)) == {"4", "2"}
    assert set(out["MARRIAGE"].astype(str)) == {"3", "1"}
    assert all(str(out[c].dtype) == "category" for c in CATEGORICAL)


def test_zero_limit_does_not_create_infinity():
    assert engineer_features(sample())["AVG_BILL_TO_LIMIT_RATIO"].between(0, 20).all()


def test_ablation_flag_returns_raw_only():
    assert "AVG_REPAY_STATUS" not in engineer_features(sample(), add_ratios=False).columns
