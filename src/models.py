"""Model training, hyperparameter tuning and final holdout evaluation."""
from pathlib import Path
import math
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)
from src.features import engineer_features, TARGET

RANDOM_STATE = 42


def build_preprocessor(X):
    """Build preprocessing that is fitted separately inside each CV fold."""
    categorical = [c for c in X.columns if X[c].dtype == "object" or str(X[c].dtype) == "category"]
    numeric = [c for c in X.columns if c not in categorical]
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    transformers = [("num", num_pipe, numeric)]
    if categorical:
        transformers.append(("cat", cat_pipe, categorical))
    return ColumnTransformer(transformers, remainder="drop")


def model_spaces():
    """Return baseline estimators and their RandomizedSearchCV spaces."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            {"model__C": [0.01, 0.1, 1, 10], "model__solver": ["liblinear"]}
        ),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {"model__max_depth": [3, 5, 8, None], "model__min_samples_split": [2, 10, 30],
             "model__min_samples_leaf": [1, 5, 10]}
        ),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1),
            {"model__n_estimators": [150, 300], "model__max_depth": [8, 14, None],
             "model__min_samples_leaf": [1, 3, 8], "model__max_features": ["sqrt", 0.7]}
        ),
        "Hist Gradient Boosting": (
            HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            {"model__learning_rate": [0.03, 0.08, 0.12], "model__max_iter": [100, 200],
             "model__max_leaf_nodes": [15, 31], "model__l2_regularization": [0, 1]}
        ),
        "Support Vector Machine": (
            SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE),
            {"model__C": [0.1, 1, 5], "model__kernel": ["rbf", "linear"],
             "model__gamma": ["scale", "auto"]}
        )
    }


def metric_row(name, stage, y_true, prob, threshold=0.5, cv_pr_auc=np.nan):
    """Calculate classification metrics at the documented 0.5 threshold."""
    pred = (np.asarray(prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "model": name,
        "stage": stage,
        "threshold": threshold,
        "cv_pr_auc": cv_pr_auc,
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, prob),
        "pr_auc": average_precision_score(y_true, prob),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
    }


def train_all(df, output_dir="models", n_iter=8):
    """Train five baselines, tune each on training folds, and evaluate once on holdout.

    Model selection uses mean cross-validation average precision, never holdout
    metrics. The holdout set is reserved for the final reported comparison.
    """
    if n_iter < 1:
        raise ValueError("n_iter must be at least 1")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    generated = Path("reports/generated")
    generated.mkdir(parents=True, exist_ok=True)

    data = engineer_features(df)
    y = df[TARGET].astype(int)
    X = data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    results, fitted, tuning_details = [], {}, []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for name, (estimator, params) in model_spaces().items():
        print(f"\n{'=' * 12} {name} {'=' * 12}", flush=True)
        preprocessor = build_preprocessor(X_train)
        baseline_pipe = Pipeline([
            ("prep", clone(preprocessor)),
            ("model", clone(estimator))
        ])

        # Baseline model: default estimator settings, fitted only on training data.
        baseline_pipe.fit(X_train, y_train)
        baseline_prob = baseline_pipe.predict_proba(X_test)[:, 1]
        results.append(metric_row(name, "baseline", y_test, baseline_prob))
        print("Baseline holdout evaluation complete.", flush=True)

        # Hyperparameter search is restricted to training data and CV folds.
        search_pipe = Pipeline([
            ("prep", clone(preprocessor)),
            ("model", clone(estimator))
        ])
        combinations = math.prod(len(values) for values in params.values())
        actual_iter = min(n_iter, combinations)
        search = RandomizedSearchCV(
            estimator=search_pipe,
            param_distributions=params,
            n_iter=actual_iter,
            scoring="average_precision",
            cv=cv,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            refit=True,
            verbose=0,
            return_train_score=True
        )
        search.fit(X_train, y_train)

        best = search.best_estimator_
        tuned_prob = best.predict_proba(X_test)[:, 1]
        results.append(metric_row(
            name, "tuned", y_test, tuned_prob,
            cv_pr_auc=float(search.best_score_)
        ))
        fitted[name] = best
        tuning_details.append({
            "model": name,
            "search_method": "RandomizedSearchCV",
            "scoring": "average_precision",
            "cv_strategy": "5-fold StratifiedKFold",
            "n_iter_requested": int(n_iter),
            "n_iter_executed": int(actual_iter),
            "best_cv_pr_auc": float(search.best_score_),
            "best_parameters": str(search.best_params_)
        })

        safe_name = name.lower().replace(" ", "_")
        joblib.dump(best, output / f"{safe_name}.joblib")
        print(f"Best CV PR-AUC: {search.best_score_:.5f}", flush=True)
        print(f"Best parameters: {search.best_params_}", flush=True)

    result_df = pd.DataFrame(results)
    tuning_df = pd.DataFrame(tuning_details)

    # Save the same evidence in the model-artifact and report-output folders.
    result_df.to_csv(output / "model_comparison.csv", index=False)
    tuning_df.to_csv(output / "best_model_parameters.csv", index=False)
    result_df.to_csv(generated / "model_comparison.csv", index=False)
    tuning_df.to_csv(generated / "best_model_parameters.csv", index=False)

    # Select the final model using CV score only. Holdout scores are not used
    # to choose the winner, avoiding test-set selection leakage.
    best_row = tuning_df.sort_values("best_cv_pr_auc", ascending=False).iloc[0]
    best_name = str(best_row["model"])
    best_model = fitted[best_name]
    joblib.dump(best_model, output / "best_model.joblib")
    (output / "best_model_name.txt").write_text(best_name, encoding="utf-8")

    selection_note = (
        f"Selected model: {best_name}\n"
        f"Selection criterion: highest mean 5-fold cross-validation average precision\n"
        f"Best CV PR-AUC: {best_row['best_cv_pr_auc']:.6f}\n"
        "The holdout test set was used only for final evaluation, not model selection.\n"
    )
    (output / "model_selection.txt").write_text(selection_note, encoding="utf-8")
    (generated / "model_selection.txt").write_text(selection_note, encoding="utf-8")

    return result_df, best_name, (X_test, y_test)


def load_best_model(path="models/best_model.joblib"):
    return joblib.load(path)
