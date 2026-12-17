"""Model training, hyperparameter tuning and final holdout evaluation."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import ParameterSampler, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from src.features import engineer_features, TARGET

RANDOM_STATE = 42
SVM_TUNING_ROWS = 5000  # RBF-SVM training cost grows quadratically with rows


def build_preprocessor(X):
    """Imputation, scaling and encoding live inside the pipeline, so they are re-fitted per CV fold."""
    categorical = [c for c in X.columns if str(X[c].dtype) in ("object", "category")]
    numeric = [c for c in X.columns if c not in categorical]
    num = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)], remainder="drop")


def model_spaces():
    """Estimator, random-search space and number of random trials per model."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=3000),
            {"model__C": [0.001, 0.01, 0.1, 1, 10, 100], "model__class_weight": [None, "balanced"]}, 12),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {"model__max_depth": [3, 4, 5, 6, 8, 10, None], "model__min_samples_split": [2, 10, 30, 100],
             "model__min_samples_leaf": [1, 10, 50, 100, 200], "model__class_weight": [None, "balanced"],
             "model__criterion": ["gini", "entropy"]}, 40),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            {"model__n_estimators": [150, 250], "model__max_depth": [8, 12, 16, None],
             "model__min_samples_leaf": [3, 10, 25, 50], "model__max_features": ["sqrt", 0.3],
             "model__class_weight": [None, "balanced_subsample"]}, 14),
        "Hist Gradient Boosting": (
            HistGradientBoostingClassifier(random_state=RANDOM_STATE, early_stopping=False),
            {"model__learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08, 0.12],
             "model__max_iter": [100, 200, 300, 500], "model__max_leaf_nodes": [7, 15, 31, 63],
             "model__min_samples_leaf": [20, 50, 100, 200],
             "model__l2_regularization": [0, 0.1, 1, 10]}, 40),
        "Support Vector Machine": (
            SVC(random_state=RANDOM_STATE),
            {"model__C": [0.1, 0.5, 1, 5, 10], "model__gamma": ["scale", 0.01, 0.03, 0.1],
             "model__class_weight": [None, "balanced"]}, 16),
    }


def split_data(df):
    X, y = engineer_features(df), df[TARGET].astype(int)
    return train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)


def make_pipeline(X, estimator):
    return Pipeline([("prep", build_preprocessor(X)), ("model", clone(estimator))])


def with_probabilities(name, pipe):
    """SVC has no native probabilities, so it is calibrated with Platt scaling."""
    if name == "Support Vector Machine":
        return CalibratedClassifierCV(pipe, method="sigmoid", cv=3, ensemble=False)
    return pipe


def metric_row(name, stage, y_true, prob, threshold=0.5, cv_pr_auc=np.nan):
    pred = (np.asarray(prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "model": name, "stage": stage, "threshold": threshold, "cv_pr_auc": cv_pr_auc,
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, prob),
        "pr_auc": average_precision_score(y_true, prob),
        "brier": float(np.mean((np.asarray(prob) - np.asarray(y_true)) ** 2)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def train_model(name, df, output_dir="models"):
    """Baseline + tuned model for one algorithm. Every trial is logged to disk,
    so an interrupted search resumes where it stopped."""
    estimator, space, n_iter = model_spaces()[name]
    X_train, X_test, y_train, y_test = split_data(df)
    safe = name.lower().replace(" ", "_")
    output, parts = Path(output_dir), Path("reports/generated/tuning")
    output.mkdir(exist_ok=True)
    parts.mkdir(parents=True, exist_ok=True)
    X_tune, y_tune = X_train, y_train
    if name == "Support Vector Machine":
        X_tune, _, y_tune, _ = train_test_split(
            X_train, y_train, train_size=SVM_TUNING_ROWS, random_state=RANDOM_STATE, stratify=y_train)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    log = parts / f"{safe}_trials.csv"
    trials = pd.read_csv(log).to_dict("records") if log.exists() else []
    sampled = list(ParameterSampler(space, n_iter=n_iter, random_state=RANDOM_STATE))
    for i, params in enumerate(sampled[len(trials):], start=len(trials)):
        pipe = make_pipeline(X_tune, estimator).set_params(**params)
        scores = cross_val_score(pipe, X_tune, y_tune, cv=cv, scoring="average_precision")
        trials.append({"trial": i, "cv_pr_auc": scores.mean(), "cv_std": scores.std(), "parameters": repr(params)})
        pd.DataFrame(trials).to_csv(log, index=False)
        print(f"{name} trial {i + 1}/{n_iter}: {scores.mean():.4f}", flush=True)
    best_i = int(pd.DataFrame(trials)["cv_pr_auc"].idxmax())
    rows = []
    for stage, params in [("baseline", {}), ("tuned", sampled[best_i])]:
        model = with_probabilities(name, make_pipeline(X_train, estimator).set_params(**params))
        model.fit(X_train, y_train)
        score = trials[best_i]["cv_pr_auc"] if stage == "tuned" else np.nan
        rows.append(metric_row(name, stage, y_test, model.predict_proba(X_test)[:, 1], cv_pr_auc=score))
    joblib.dump(model, output / f"{safe}.joblib", compress=3)
    pd.DataFrame(rows).to_csv(parts / f"{safe}_metrics.csv", index=False)


def load_best_model(path="models/best_model.joblib"):
    return joblib.load(path)
