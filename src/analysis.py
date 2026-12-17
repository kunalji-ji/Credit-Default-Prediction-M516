"""Post-training analysis: selection, cost threshold, bootstrap, ablation, fairness, explanations."""
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from src.features import engineer_features, SENSITIVE
from src.models import split_data, make_pipeline, model_spaces, RANDOM_STATE

OUT = Path("reports/generated")
FN_COST = 5  # assumption: a missed default costs five times a false alarm
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def cost(y, pred, ratio=FN_COST):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return (ratio * fn + fp) / len(y)


def best_threshold(y, prob, ratio=FN_COST):
    grid = np.arange(0.02, 0.81, 0.005)
    return float(grid[np.argmin([cost(y, prob >= t, ratio) for t in grid])])


def age_band(age):
    return pd.cut(age, [0, 29, 45, 200], labels=["<30", "30-45", ">45"]).astype(str)


def groups(X):
    return {"SEX": X["SEX"].astype(str), "AGE": age_band(X["AGE"]),
            "EDUCATION": X["EDUCATION"].astype(str), "MARRIAGE": X["MARRIAGE"].astype(str)}


def group_table(y, pred, g):
    frame = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(pred).astype(int), "g": np.asarray(g)})
    return pd.DataFrame([{
        "group": name, "n": len(d), "default_rate": d.y.mean(), "selection_rate": d.p.mean(),
        "tpr": d.p[d.y == 1].mean(), "fpr": d.p[d.y == 0].mean()} for name, d in frame.groupby("g")])


def gaps(y, pred, G):
    row = {}
    for attr in ["SEX", "AGE"]:
        t = group_table(y, pred, G[attr])
        for metric in ["selection_rate", "tpr", "fpr"]:
            row[f"{attr.lower()}_{metric}_gap"] = t[metric].max() - t[metric].min()
    return row


def group_thresholds(y, prob, g, target_tpr):
    """One threshold per group giving the same recall, learned on out-of-fold training data."""
    return {name: float(np.quantile(prob[(g == name) & (y == 1)], 1 - target_tpr)) for name in np.unique(g)}


def load(name):
    return joblib.load(f"models/{name.lower().replace(' ', '_')}.joblib")


def run_analysis(df):
    X_train, X_test, y_train, y_test = split_data(df)
    ytr, yte = y_train.to_numpy(), y_test.to_numpy()
    metrics = pd.concat([pd.read_csv(f) for f in sorted((OUT / "tuning").glob("*_metrics.csv"))])
    metrics.to_csv(OUT / "model_comparison.csv", index=False)
    Path("models/model_comparison.csv").write_text((OUT / "model_comparison.csv").read_text())
    rows = []
    for f in sorted((OUT / "tuning").glob("*_trials.csv")):
        d = pd.read_csv(f); r = d.loc[d.cv_pr_auc.idxmax()]
        rows.append({"model": f.name.replace("_trials.csv", ""), "trials": len(d), "best_cv_pr_auc": r.cv_pr_auc,
                     "cv_std": r.cv_std, "best_parameters": r.parameters})
    pd.DataFrame(rows).to_csv(OUT / "best_model_parameters.csv", index=False)

    tuned = metrics[metrics.stage == "tuned"].sort_values("cv_pr_auc", ascending=False)
    name = tuned.iloc[0]["model"]
    model = load(name)
    joblib.dump(model, "models/best_model.joblib", compress=3)
    (OUT / "model_selection.txt").write_text(f"Selected by 5-fold CV PR-AUC: {name}\n")

    oof = cross_val_predict(clone(model), X_train, y_train, cv=CV, method="predict_proba")[:, 1]
    prob = model.predict_proba(X_test)[:, 1]
    thr = best_threshold(ytr, oof)
    Path("models/threshold.txt").write_text(f"{thr:.3f}")
    pd.DataFrame([{
        "cost_ratio": r, "threshold": (t := best_threshold(ytr, oof, r)),
        "test_cost": cost(yte, prob >= t, r), "test_cost_at_0.5": cost(yte, prob >= 0.5, r),
        "recall": (prob[yte == 1] >= t).mean(), "flagged": (prob >= t).mean()}
        for r in [2, 3, 5, 10]]).to_csv(OUT / "threshold_sensitivity.csv", index=False)

    rng = np.random.default_rng(RANDOM_STATE)
    others = {m: load(m).predict_proba(X_test)[:, 1] for m in model_spaces()}
    boot = {m: [] for m in others}
    for _ in range(1000):
        i = rng.integers(0, len(yte), len(yte))
        for m, p in others.items():
            boot[m].append(average_precision_score(yte[i], p[i]))
    pd.DataFrame([{
        "model": m, "pr_auc": average_precision_score(yte, others[m]),
        "low": np.percentile(boot[m], 2.5), "high": np.percentile(boot[m], 97.5),
        "diff_low": np.percentile(np.subtract(boot[name], boot[m]), 2.5),
        "diff_high": np.percentile(np.subtract(boot[name], boot[m]), 97.5)} for m in others]
    ).to_csv(OUT / "bootstrap_ci.csv", index=False)

    estimator = model_spaces()[name][0]
    best = {k: v for k, v in model.get_params().items() if k.startswith("model__")}
    rows = []
    for label, ratios in [("raw variables", False), ("raw + engineered", True)]:
        Xa = engineer_features(df, add_ratios=ratios).loc[X_train.index]
        p = cross_val_predict(make_pipeline(Xa, estimator).set_params(**best), Xa, y_train, cv=CV,
                              method="predict_proba")[:, 1]
        rows.append({"features": label, "n": Xa.shape[1], "oof_pr_auc": average_precision_score(ytr, p)})
    pd.DataFrame(rows).to_csv(OUT / "ablation.csv", index=False)

    Gtr, Gte = groups(X_train), groups(X_test)
    pred = prob >= thr
    for attr, g in Gte.items():
        group_table(yte, pred, g).to_csv(OUT / f"fairness_by_{attr.lower()}.csv", index=False)

    def summary(label, p, auc_prob):
        return {"strategy": label, "pr_auc": average_precision_score(yte, auc_prob),
                "recall": p[yte == 1].mean(), "flagged": p.mean(), "cost": cost(yte, p), **gaps(yte, p, Gte)}

    results = [summary("Selected model", pred, prob)]
    blind_tr, blind_te = X_train.drop(columns=SENSITIVE), X_test.drop(columns=SENSITIVE)
    blind = make_pipeline(blind_tr, estimator).set_params(**best)
    boof = cross_val_predict(blind, blind_tr, y_train, cv=CV, method="predict_proba")[:, 1]
    bprob = blind.fit(blind_tr, y_train).predict_proba(blind_te)[:, 1]
    results.append(summary("Sensitive features removed", bprob >= best_threshold(ytr, boof), bprob))
    target = (oof[ytr == 1] >= thr).mean()
    for attr in ["SEX", "AGE"]:
        cuts = group_thresholds(ytr, oof, Gtr[attr].to_numpy(), target)
        results.append(summary(f"Group thresholds by {attr}", prob >= Gte[attr].map(cuts).to_numpy(), prob))
    pd.DataFrame(results).to_csv(OUT / "mitigation.csv", index=False)

    def save(fig, filename):
        fig.tight_layout(); fig.savefig(OUT / filename, dpi=180); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    for m, p in others.items():
        PrecisionRecallDisplay.from_predictions(yte, p, ax=ax[0], name=m)
        RocCurveDisplay.from_predictions(yte, p, ax=ax[1], name=m)
    ax[0].set_title("Precision-recall"); ax[1].set_title("ROC")
    for a in ax:
        a.legend(fontsize=6)
    save(fig, "roc_pr_curves.png")

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for a, t in zip(ax, [0.5, thr]):
        ConfusionMatrixDisplay.from_predictions(yte, prob >= t, ax=a, colorbar=False,
                                                display_labels=["No default", "Default"])
        a.set_title(f"Threshold {t:.3f}")
    save(fig, "confusion_matrices.png")

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    frac, mean = calibration_curve(yte, prob, n_bins=10, strategy="quantile")
    ax[0].plot(mean, frac, "o-", label=name); ax[0].plot([0, 1], [0, 1], "--", color="grey")
    ax[0].set(title="Calibration (test)", xlabel="Predicted probability", ylabel="Observed default rate")
    ax[0].legend()
    grid = np.linspace(0.02, 0.8, 150)
    ax[1].plot(grid, [cost(yte, prob >= t) for t in grid])
    ax[1].axvline(thr, color="red", ls="--", label=f"chosen on training data: {thr:.3f}")
    ax[1].set(title="Expected cost per customer (test)", xlabel="Threshold", ylabel="Cost units")
    ax[1].legend()
    save(fig, "calibration_cost.png")

    imp = permutation_importance(model, X_test, y_test, scoring="average_precision",
                                 n_repeats=5, random_state=RANDOM_STATE)
    table = pd.DataFrame({"feature": X_test.columns, "importance": imp.importances_mean,
                          "std": imp.importances_std}).sort_values("importance", ascending=False)
    table.to_csv(OUT / "permutation_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    top = table.head(10)[::-1]
    ax.barh(top.feature, top.importance, xerr=top["std"])
    ax.set(title="Permutation importance (test)", xlabel="Drop in PR-AUC")
    save(fig, "permutation_importance.png")

    if name != "Support Vector Machine":
        prep, est = model.named_steps["prep"], model.named_steps["model"]
        sample = X_test.sample(1000, random_state=RANDOM_STATE)
        names = [n.split("__")[1] for n in prep.get_feature_names_out()]
        Z = np.asarray(prep.transform(sample))
        values = shap.TreeExplainer(est)(pd.DataFrame(Z, columns=names))
        if values.values.ndim == 3:
            values = values[:, :, 1]
        shap.plots.beeswarm(values, max_display=10, show=False)
        save(plt.gcf(), "shap_summary.png")
        shap.plots.waterfall(values[int(np.argmax(model.predict_proba(sample)[:, 1]))], max_display=8, show=False)
        save(plt.gcf(), "shap_customer.png")
    print("Analysis complete. Selected:", name, "threshold:", round(thr, 3), flush=True)
