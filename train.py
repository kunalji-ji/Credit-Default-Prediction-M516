import argparse
import json
from pathlib import Path
from src.data import load_data, validate_data
from src.models import train_all
from src.evaluate import save_evaluation_plots
from src.fairness import group_fairness_report
from src.explainability import save_permutation_importance

def main():
    parser = argparse.ArgumentParser(description="Train credit default prediction models.")
    parser.add_argument("--data", default=None, help="Optional local Excel dataset path")
    parser.add_argument("--n-iter", type=int, default=8, help="Randomised search trials per model")
    args = parser.parse_args()
    df = load_data(args.data)
    audit = validate_data(df)
    print("Dataset audit:", audit)
    generated_dir = Path("reports/generated")
    generated_dir.mkdir(parents=True, exist_ok=True)
    (generated_dir / "dataset_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    df["DEFAULT_NEXT_MONTH"].value_counts(dropna=False).sort_index().rename_axis(
        "target_class"
    ).reset_index(name="records").to_csv(
        generated_dir / "class_distribution.csv", index=False
    )
    results, best_name, test_data = train_all(df, n_iter=args.n_iter)
    from src.models import load_best_model
    model = load_best_model()
    X_test, y_test = test_data
    save_evaluation_plots(model, X_test, y_test)
    save_permutation_importance(model, X_test, y_test)
    predictions = model.predict(X_test)
    for sensitive_col in [c for c in ["SEX", "EDUCATION", "MARRIAGE"] if c in X_test.columns]:
        fairness = group_fairness_report(y_test, predictions, X_test[sensitive_col])
        fairness.to_csv(f"reports/generated/fairness_by_{sensitive_col.lower()}.csv")
    print(results.to_string(index=False))
    print(f"Best model selected by 5-fold CV PR-AUC: {best_name}")
    print("Saved: models/model_comparison.csv")
    print("Saved: models/best_model_parameters.csv")
    print("Saved: reports/generated/model_comparison.csv")
    print("Saved: reports/generated/best_model_parameters.csv")
    print("Saved: reports/generated/dataset_audit.json and class_distribution.csv")
    print("Saved: evaluation plots, fairness reports and permutation importance in reports/generated/")

if __name__ == "__main__":
    main()
