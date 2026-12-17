# Saved models

The `.joblib` files are binary (serialised scikit-learn pipelines), so GitHub cannot preview them. This file lists what each one is.

| File | Content |
|---|---|
| `best_model.joblib` | The selected model: histogram gradient boosting, tuned (used by `app.py`) |
| `hist_gradient_boosting.joblib` | Tuned histogram gradient boosting |
| `random_forest.joblib` | Tuned random forest |
| `decision_tree.joblib` | Tuned decision tree |
| `logistic_regression.joblib` | Tuned logistic regression |
| `support_vector_machine.joblib` | Tuned RBF-SVM with Platt (sigmoid) calibration |
| `threshold.txt` | Decision threshold (0.170) from the 5:1 cost ratio, chosen on out-of-fold training predictions |
| `model_comparison.csv` | Baseline and tuned metrics for all five models (copy of `reports/generated/model_comparison.csv`) |

Selected model, best random-search settings (40 configurations, 5-fold stratified CV, PR-AUC 0.563): `min_samples_leaf` 20, `max_leaf_nodes` 7, `max_iter` 200, `learning_rate` 0.08, `l2_regularization` 1. All tuned settings and trial logs are in `reports/generated/best_model_parameters.csv` and `reports/generated/tuning/`.

Load a model in Python:
```python
import joblib
model = joblib.load("models/best_model.joblib")
```
The files were saved with scikit-learn 1.9.1. To rebuild them with your own version, run `python train.py`.
