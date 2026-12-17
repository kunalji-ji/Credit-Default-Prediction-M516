"""Legacy helper from the first version of the project, kept for reference. It is not used by train.py; the current pipeline uses src/analysis.py."""
from fairlearn.metrics import MetricFrame, selection_rate, true_positive_rate, false_positive_rate

def group_fairness_report(y_true, y_pred, sensitive_features):
    metrics = {
        "selection_rate": selection_rate,
        "true_positive_rate": true_positive_rate,
        "false_positive_rate": false_positive_rate,
    }
    frame = MetricFrame(metrics=metrics, y_true=y_true, y_pred=y_pred,
                        sensitive_features=sensitive_features)
    return frame.by_group
