"""Reproducible entry point: python train.py  (resumable; every tuning trial is logged)."""
import json
from pathlib import Path
from src.data import load_data, validate_data
from src.models import model_spaces, train_model
from src.analysis import run_analysis


def main():
    df = load_data()
    out = Path("reports/generated")
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_audit.json").write_text(json.dumps(validate_data(df), indent=2))
    df["DEFAULT_NEXT_MONTH"].value_counts().sort_index().rename_axis("target_class") \
        .reset_index(name="records").to_csv(out / "class_distribution.csv", index=False)
    for name in model_spaces():
        if not (out / "tuning" / f"{name.lower().replace(' ', '_')}_metrics.csv").exists():
            train_model(name, df)
    run_analysis(df)


if __name__ == "__main__":
    main()
