# Fairness-Aware and Explainable Credit Default Prediction

**Student:** Kunal Singh  
**Student ID:** GH1039524  
**Module:** M516 – Business Project in Big Data & AI  
**Institution:** GISMA University of Applied Sciences

## Research question
How effectively can supervised machine-learning models identify next-month credit-card default risk from historical repayment and billing behaviour, and how do model tuning and group-level error analysis affect the interpretation of those predictions?

## Dataset
UCI Machine Learning Repository: Default of Credit Card Clients  
Direct dataset page: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients  
Direct archive used by the downloader: https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip

The dataset is downloaded automatically. Do not redistribute the dataset without checking the UCI terms.

## Environment and run
Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train.py --n-iter 8
streamlit run app.py
```

The first training run may take several minutes. SVM and model search can be computationally expensive. Reduce `--n-iter` for a quick smoke test. The default is 8 random parameter combinations per model, evaluated using five-fold stratified cross-validation. Use `--n-iter 1` for a quick pipeline smoke test; use the required/full setting for the final experiment.

## Project structure
- `src/data.py`: UCI download, loading and data audit.
- `src/features.py`: domain-informed feature engineering.
- `src/models.py`: preprocessing pipelines, five models, randomized hyperparameter search and metrics.
- `src/evaluate.py`: confusion matrix, ROC and precision-recall plots.
- `src/fairness.py`: group-level selection-rate, true-positive-rate and false-positive-rate comparison.
- `src/explainability.py`: permutation-based global feature importance.
- `train.py`: reproducible training entry point.
- `app.py`: Streamlit interface.
- `tests/`: lightweight feature tests.

## Important methodological notes
1. The target is `DEFAULT_NEXT_MONTH` (1 = default, 0 = no default).
2. A stratified random holdout is used in this baseline because the UCI dataset is cross-sectional rather than a timestamped sequence. A fixed random seed supports reproducibility.
3. Hyperparameter search uses `RandomizedSearchCV` and optimises average precision (PR-AUC), which is informative when the positive class is less frequent.
4. Five-fold `StratifiedKFold` cross-validation is used within the training split. Preprocessing is part of the pipeline, so imputers, scalers and encoders are fitted within each training fold.
5. The best model is selected using its mean cross-validation PR-AUC. The held-out test set is used only for final performance reporting and is not used to choose the winner.
6. Sensitive attributes are retained in the baseline model to reproduce the dataset's predictive task. Fairness analysis should compare group metrics and discuss whether sensitive features should be excluded or handled under an appropriate policy.
7. Do not interpret predictions as actual lending decisions. The model is an academic decision-support prototype and may encode historical bias.
8. Results are not pre-filled: run the pipeline and report the generated values. Never invent performance figures.

## Generated evidence
After `python train.py --n-iter 8` completes, inspect:
- `models/model_comparison.csv`: baseline and tuned holdout metrics for all five models (accuracy, precision, recall, F1, ROC-AUC, PR-AUC and confusion-matrix counts).
- `models/best_model_parameters.csv`: best hyperparameters and best cross-validation PR-AUC for each tuned model.
- `models/model_selection.txt`: selected model and the CV-only selection rule.
- `reports/generated/dataset_audit.json` and `class_distribution.csv`: dataset audit and target-class distribution.
- `reports/generated/model_comparison.csv` and `best_model_parameters.csv`: report-ready copies of the model results and tuning evidence.
- `reports/generated/confusion_matrix.png`, `roc_curve.png` and `precision_recall_curve.png`: final selected model plots.

Use the actual generated CSV values in the assessment report. Do not use the synthetic smoke-test values or invent performance scores.

## Reproducibility
Record Python/package versions, random seed, dataset version, run date, best parameters and model comparison output in the report. Commit code and documentation before the assessment deadline; the M516 brief warns that repository changes after the deadline may be treated as late work.

## Academic integrity
Use this repository only in accordance with the specific AI-assistance permission and disclosure rules given by the module tutor. Review, understand, test and be able to explain every component before submission.
