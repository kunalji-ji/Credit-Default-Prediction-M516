"""Legacy helper from the first version of the project, kept for reference. It is not used by train.py; the current pipeline uses src/analysis.py."""
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay

def save_evaluation_plots(model, X_test, y_test, output_dir="reports/generated"):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, colorbar=False)
    fig.tight_layout(); fig.savefig(out/"confusion_matrix.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, prob, ax=ax)
    fig.tight_layout(); fig.savefig(out/"roc_curve.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    PrecisionRecallDisplay.from_predictions(y_test, prob, ax=ax)
    fig.tight_layout(); fig.savefig(out/"precision_recall_curve.png", dpi=160); plt.close(fig)
