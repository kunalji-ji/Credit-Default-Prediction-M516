# Cost-Sensitive, Fair and Explainable Credit Default Prediction

**Student:** Kunal Singh | **Student ID:** GH1039524  
**Module:** M516 Business Project in Big Data & AI, GISMA University of Applied Sciences  
**Repository:** https://github.com/kunalji-ji/Credit-Default-Prediction-M516  
**Video demonstration (3-5 min):** [https://youtu.be/O0WNZLZXDcE](https://youtu.be/O0WNZLZXDcE)  
**Dataset:** UCI "Default of Credit Card Clients" (Yeh and Lien, 2009), 30,000 customers, 23 predictors  
https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

## Research question
How well can supervised models predict next-month credit-card default from repayment and billing history, how much does hyper-parameter tuning change the answer, and what happens when predictions are turned into cost-aware, fairness-checked decisions?

## What the project does
1. Audits and cleans the data (undocumented category codes merged; no missing values or duplicates).
2. Engineers 8 behavioural features (delay counts, bill-to-limit ratio, payment-to-bill ratio, ...).
3. Tunes **five** models (logistic regression, decision tree, random forest, histogram gradient boosting, SVM) with random search, 5-fold stratified CV and PR-AUC as objective (122 configurations in total).
4. Selects the model by cross-validated PR-AUC only; the 6,000-row test set is used once.
5. Chooses a decision threshold from a stated cost ratio (missed default = 5 x false alarm) on out-of-fold training data.
6. Reports bootstrap confidence intervals, a feature ablation, calibration, a fairness audit (sex, age) with three mitigation strategies, and SHAP / permutation explanations.
7. Serves the model in a Streamlit app.

## Architecture and pipeline
These are Figures 1 and 2 of the report. Figure 1 is `docs/figures/fig_architecture.png`; Figure 2 is `docs/architecture.png`, rendered from `docs/architecture.mmd`.

![System architecture](docs/figures/fig_architecture.png)

![Pipeline flow](docs/architecture.png)

## Run it
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py          # from scratch about 25-30 min on one CPU core; resumable (every trial is logged), so with saved results it re-runs only the analysis in about a minute
streamlit run app.py
pytest -q                # unit tests for the feature engineering
```
The dataset is included in `data/` and is downloaded from UCI if missing.

Tested with Python 3.13, scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3, shap 0.54.1, streamlit 1.68.0 (see `requirements.txt` for minimum versions).
The saved `.joblib` models were written with these versions. If loading them fails on a much older or newer scikit-learn, run `python train.py` to rebuild them.

## Structure
| Path | Purpose |
|---|---|
| `src/data.py` | loading and audit |
| `src/features.py` | cleaning and feature engineering |
| `src/models.py` | pipelines, search spaces, tuning loop, metrics |
| `src/analysis.py` | selection, threshold, bootstrap, ablation, fairness, SHAP |
| `src/evaluate.py`, `src/fairness.py`, `src/explainability.py` | original helper modules, kept for reference; the pipeline now uses `src/analysis.py` (`src/fairness.py` also needs `pip install fairlearn`) |
| `train.py` | reproducible entry point |
| `app.py` | Streamlit interface |
| `tests/` | unit tests |
| `data/` | the UCI Excel workbook (`credit_card_clients.xls`) and `data/README.md` (source, columns) |
| `models/` | saved tuned models, selected model (`best_model.joblib`), decision threshold (`threshold.txt`) and `models/README.md` (what each file is) |
| `reports/generated/` | every table and figure used in the report, plus the tuning logs |
| `docs/` | architecture diagram source and figures; `report_results_template.md` is the original template, kept for reference |
| `requirements.txt` | Python packages (minimum versions) |
| `LICENSE` | MIT licence |

## Headline results (6,000-customer test set, seed 42)
| Model (tuned) | CV PR-AUC | Test PR-AUC | Test ROC-AUC |
|---|---:|---:|---:|
| **Hist. gradient boosting (selected)** | 0.563 | 0.560 | 0.782 |
| Random forest | 0.560 | 0.551 | 0.776 |
| Decision tree | 0.535 | 0.533 | 0.762 |
| SVM (RBF, Platt-calibrated) | 0.527 | 0.506 | 0.716 |
| Logistic regression | 0.512 | 0.503 | 0.733 |

At the cost-based threshold (0.17) the selected model finds 72.6% of defaulters and cuts expected cost by 25% versus the default 0.5 threshold. All numbers are produced by `python train.py`; see `reports/generated/`.

## Limitations
Taiwanese cross-sectional data from 2005 with a random (not temporal) split; the 5:1 cost ratio is an assumption; the model is an academic prototype and not a lending decision tool.
