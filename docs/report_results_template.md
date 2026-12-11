# Results evidence to insert after running the experiments

Run the complete experiment from the project root:

```bash
python train.py --n-iter 8
```

Do not fill this page with assumed values. Copy the measured values from `models/model_comparison.csv` and `models/best_model_parameters.csv` after a successful run.

## Dataset and preprocessing evidence

Record the values from `reports/generated/dataset_audit.json`:

| Audit item | Measured value |
|---|---:|
| Rows | |
| Columns | |
| Duplicate rows | |
| Missing cells | |
| Default rate | |

The class distribution is in `reports/generated/class_distribution.csv`. The pipeline uses a stratified 80/20 train-test split. Imputation, scaling and categorical encoding are placed inside the model pipeline and fitted within cross-validation folds to avoid fitting preprocessing on validation/test data.

Dataset source: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

## Baseline versus tuned model results

| Model | Stage | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Baseline | | | | | | |
| Logistic Regression | Tuned | | | | | | |
| Decision Tree | Baseline | | | | | | |
| Decision Tree | Tuned | | | | | | |
| Random Forest | Baseline | | | | | | |
| Random Forest | Tuned | | | | | | |
| Hist Gradient Boosting | Baseline | | | | | | |
| Hist Gradient Boosting | Tuned | | | | | | |
| Support Vector Machine | Baseline | | | | | | |
| Support Vector Machine | Tuned | | | | | | |

## Hyperparameter tuning evidence

`RandomizedSearchCV` searches the parameter spaces defined for all five classifiers. The search uses five-fold stratified cross-validation and average precision as the scoring metric. The number of random parameter combinations per model is set by `--n-iter` (8 by default). The model-selection decision uses the highest mean cross-validation PR-AUC; the held-out test set is reserved for final evaluation.

Copy the measured best settings and CV score from `models/best_model_parameters.csv`:

| Model | Best CV PR-AUC | Best parameters |
|---|---:|---|
| Logistic Regression | | |
| Decision Tree | | |
| Random Forest | | |
| Hist Gradient Boosting | | |
| Support Vector Machine | | |

## Critical evaluation

Discuss the measured differences between baseline and tuned models. Do not assume tuning improved every metric. Explain the trade-off between false positives and false negatives using the `tn`, `fp`, `fn` and `tp` columns in the model comparison CSV. Explain why PR-AUC is relevant to the minority default class. Identify the selected model using its cross-validation PR-AUC and report its separate holdout metrics.

Include the generated `confusion_matrix.png`, `roc_curve.png` and `precision_recall_curve.png` from `reports/generated/`. Discuss group-level fairness outputs and permutation feature importance only after confirming those files were generated successfully.
