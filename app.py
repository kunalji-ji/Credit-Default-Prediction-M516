import streamlit as st
import pandas as pd
from pathlib import Path
from src.data import load_data, validate_data
from src.features import engineer_features
from src.models import load_best_model

st.set_page_config(page_title="Credit Risk Intelligence", page_icon="📊", layout="wide")
st.title("Credit Risk Intelligence")
st.caption("Educational decision-support prototype using the UCI Default of Credit Card Clients dataset.")

model_path = Path("models/best_model.joblib")
if not model_path.exists():
    st.warning("No trained model found. Run `python train.py` first.")
    st.stop()

model = load_best_model()
tab1, tab2, tab3 = st.tabs(["Dataset overview", "Customer prediction", "Model evaluation"])

with tab1:
    try:
        df = load_data()
        audit = validate_data(df)
        c1, c2, c3 = st.columns(3)
        c1.metric("Records", f"{audit['rows']:,}")
        c2.metric("Predictors", audit["columns"] - 2)  # excludes ID and target
        c3.metric("Observed default rate", f"{audit['target_rate']:.1%}")
        st.write("Sample records")
        st.dataframe(df.head(20), width="stretch")
        st.bar_chart(df["DEFAULT_NEXT_MONTH"].value_counts().sort_index())
    except Exception as exc:
        st.error(f"Dataset could not be loaded: {exc}")

with tab2:
    st.info("Enter the customer's recorded attributes. Values are model inputs, not a lending decision.")
    status = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]
    with st.form("customer"):
        a, b, c = st.columns(3)
        limit_bal = a.number_input("Credit limit (NT$)", min_value=0, value=100000, step=10000)
        age = b.number_input("Age", min_value=18, max_value=100, value=35)
        sex = c.selectbox("Sex code (dataset coding)", [1, 2])
        education = a.selectbox("Education code", [1, 2, 3, 4], index=1)
        marriage = b.selectbox("Marriage code", [1, 2, 3], index=1)
        st.write("Repayment status, most recent month first (-1 = paid duly, 1+ = months delayed)")
        pay = [col.selectbox(label, status, index=2, key=label) for col, label in
               zip(st.columns(6), ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"])]
        st.write("Bill amounts, most recent month first")
        bills = [col.number_input(f"BILL_AMT{i + 1}", value=30000, key=f"b{i}") for i, col in enumerate(st.columns(6))]
        st.write("Payment amounts, most recent month first")
        paid = [col.number_input(f"PAY_AMT{i + 1}", value=3000, key=f"p{i}") for i, col in enumerate(st.columns(6))]
        submitted = st.form_submit_button("Estimate default probability")
    if submitted:
        row = {"LIMIT_BAL": limit_bal, "SEX": sex, "EDUCATION": education, "MARRIAGE": marriage, "AGE": age}
        row.update(dict(zip(["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"], pay)))
        row.update({f"BILL_AMT{i + 1}": v for i, v in enumerate(bills)})
        row.update({f"PAY_AMT{i + 1}": v for i, v in enumerate(paid)})
        prob = float(model.predict_proba(engineer_features(pd.DataFrame([row])))[:, 1][0])
        threshold_file = Path("models/threshold.txt")
        threshold = float(threshold_file.read_text()) if threshold_file.exists() else 0.5
        st.metric("Estimated probability of default next month", f"{prob:.1%}")
        if prob >= threshold:
            st.error(f"FLAG for review: probability is above the cost-based threshold ({threshold:.1%}).")
        else:
            st.success(f"Not flagged: probability is below the cost-based threshold ({threshold:.1%}).")
        st.caption("Academic demonstration only; not financial advice or a credit decision.")

with tab3:
    gen = Path("reports/generated")
    if (gen / "model_comparison.csv").exists():
        results = pd.read_csv(gen / "model_comparison.csv")
        st.dataframe(results, width="stretch")
        tuned = results[results.stage == "tuned"].set_index("model")
        st.bar_chart(tuned[["precision", "recall", "f1", "roc_auc", "pr_auc"]])
        for img in ["roc_pr_curves.png", "confusion_matrices.png", "calibration_cost.png",
                    "shap_summary.png", "permutation_importance.png"]:
            if (gen / img).exists():
                st.image(str(gen / img))
        if (gen / "mitigation.csv").exists():
            st.dataframe(pd.read_csv(gen / "mitigation.csv"), width="stretch")
    else:
        st.info("Run training to generate model comparison metrics.")
