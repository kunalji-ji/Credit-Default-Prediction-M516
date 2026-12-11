from pathlib import Path
import zipfile
import urllib.request
import pandas as pd

DATA_DIR = Path("data")
ZIP_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
LOCAL_NAMES = (
    "default_of_credit_card_clients.xls",
    "default_of_credit_card_clients.xlsx",
    "credit_card_clients.xls",
    "credit_card_clients.xlsx",
    "credit_card_clients.xlsx.xls",
)

def download_dataset(force=False):
    DATA_DIR.mkdir(exist_ok=True)
    if not force:
        for name in LOCAL_NAMES:
            candidate = DATA_DIR / name
            if candidate.is_file():
                return candidate
    zip_path = DATA_DIR / "credit_default.zip"
    try:
        urllib.request.urlretrieve(ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            candidates = [n for n in zf.namelist() if n.lower().endswith((".xls", ".xlsx"))]
            if not candidates:
                raise FileNotFoundError("No Excel dataset found inside the UCI archive.")
            extracted = zf.extract(candidates[0], DATA_DIR)
            destination = DATA_DIR / "default_of_credit_card_clients.xls"
            Path(extracted).replace(destination)
        return destination
    except Exception as exc:
        raise FileNotFoundError(
            "Dataset not found. Put the UCI Excel workbook in the data folder. "
            "Accepted names are listed in data/README.md. If downloading fails, use the local file. "
            f"Original download error: {exc}"
        ) from exc

def load_data(path=None):
    path = Path(path) if path else download_dataset()
    df = pd.read_excel(path, header=1)
    df.columns = [str(c).strip().upper() for c in df.columns]
    if "DEFAULT PAYMENT NEXT MONTH" not in df.columns:
        raise ValueError("Expected target column was not found. Inspect the UCI Excel file and ensure the correct workbook is used.")
    df = df.rename(columns={"DEFAULT PAYMENT NEXT MONTH": "DEFAULT_NEXT_MONTH"})
    return df

def validate_data(df):
    required = {"DEFAULT_NEXT_MONTH", "LIMIT_BAL", "AGE", "SEX", "EDUCATION", "MARRIAGE"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicates": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "target_rate": float(df["DEFAULT_NEXT_MONTH"].mean())
    }
