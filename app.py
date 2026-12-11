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
        c2.metric("Features", audit["columns"] - 1)
        c3.metric("Observed default rate", f"{audit['target_rate']:.1%}")
        st.write("Sample records")
        st.dataframe(df.head(20), use_container_width=True)
        st.bar_chart(df["DEFAULT_NEXT_MONTH"].value_counts().sort_index())
    except Exception as exc:
        st.error(f"Dataset could not be loaded: {exc}")

with tab2:
    st.info("Enter the customer's recorded financial and repayment attributes. Values are model inputs, not a lending decision.")
    with st.form("customer"):
        a, b, c = st.columns(3)
        limit_bal = a.number_input("Credit limit (NT$)", min_value=0, value=100000, step=10000)
        age = b.number_input("Age", min_value=18, max_value=100, value=35)
        sex = c.selectbox("Sex code (dataset coding)", [1, 2])
        education = a.selectbox("Education code", [1, 2, 3, 4, 5, 6, 0], index=1)
        marriage = b.selectbox("Marriage code", [1, 2, 3, 0], index=1)
        pay0 = c.selectbox("Most recent repayment status (PAY_0)", [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])
        pay2 = a.selectbox("PAY_2", [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])
        pay3 = b.selectbox("PAY_3", [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])
        bill1 = c.number_input("Most recent bill amount", value=30000)
        bill2 = a.number_input("Previous bill amount", value=25000)
        bill3 = b.number_input("Bill amount 3 months ago", value=20000)
        payamt1 = c.number_input("Most recent payment amount", value=5000)
        payamt2 = a.number_input("Previous payment amount", value=4000)
        payamt3 = b.number_input("Payment amount 3 months ago", value=3000)
        submitted = st.form_submit_button("Estimate default probability")
    if submitted:
        row = {
            "LIMIT_BAL": limit_bal, "SEX": sex, "EDUCATION": education, "MARRIAGE": marriage, "AGE": age,
            "PAY_0": pay0, "PAY_2": pay2, "PAY_3": pay3, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
            "BILL_AMT1": bill1, "BILL_AMT2": bill2, "BILL_AMT3": bill3, "BILL_AMT4": 0, "BILL_AMT5": 0, "BILL_AMT6": 0,
            "PAY_AMT1": payamt1, "PAY_AMT2": payamt2, "PAY_AMT3": payamt3, "PAY_AMT4": 0, "PAY_AMT5": 0, "PAY_AMT6": 0
        }
        X = engineer_features(pd.DataFrame([row]))
        prob = float(model.predict_proba(X)[:, 1][0])
        st.metric("Estimated probability of default next month", f"{prob:.1%}")
        st.caption("This is a model estimate for academic demonstration, not financial advice or a credit approval recommendation.")

with tab3:
    comparison = Path("models/model_comparison.csv")
    if comparison.exists():
        results = pd.read_csv(comparison)
        st.dataframe(results, use_container_width=True)
        tuned = results[results.stage == "tuned"].set_index("model")
        st.bar_chart(tuned[["precision", "recall", "f1", "roc_auc", "pr_auc"]])
    else:
        st.info("Run training to generate model comparison metrics.")
