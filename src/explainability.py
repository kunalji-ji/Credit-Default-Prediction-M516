"""Legacy helper from the first version of the project, kept for reference. It is not used by train.py; the current pipeline uses src/analysis.py."""
from pathlib import Path
import pandas as pd
from sklearn.inspection import permutation_importance

def save_permutation_importance(model, X_test, y_test, output_dir="reports/generated", n_repeats=5):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = permutation_importance(model, X_test, y_test, scoring="average_precision",
                                   n_repeats=n_repeats, random_state=42, n_jobs=-1)
    frame = pd.DataFrame({"feature": X_test.columns, "importance_mean": result.importances_mean,
                          "importance_std": result.importances_std})
    frame.sort_values("importance_mean", ascending=False).to_csv(out / "permutation_importance.csv", index=False)
    return frame.sort_values("importance_mean", ascending=False)
