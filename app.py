import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.append(str(BASE / "src"))

import joblib
import pandas as pd
import streamlit as st
from prediction import predict_risk

st.set_page_config(page_title="Credit Scoring Model", page_icon="💳")
st.title("💳 Credit Scoring Model")
st.write("Estimates good or bad credit risk. CodeAlpha ML Internship, Task 1.")
st.warning("Educational use only. Not a real loan approval or rejection.")

@st.cache_resource
def load_model():
    return joblib.load(BASE / "models" / "credit_model.pkl")

try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load the model: {e}")
    st.stop()

def opts(text, start=1):
    return {i: label for i, label in enumerate(text.split("|"), start)}

fields = {
    "status": ("Checking account", opts("No account|Below 0 DM|0 to <200 DM|200+ DM or salary 1+ year")),
    "credit_history": ("Credit history", opts("Past payment delay|Critical account / credits elsewhere|No credits or all repaid|Existing credits repaid so far|All credits at this bank repaid", 0)),
    "purpose": ("Purpose", {0: "Other", 1: "New car", 2: "Used car", 3: "Furniture", 4: "Radio/TV", 5: "Appliances", 6: "Repairs", 8: "Vacation", 9: "Retraining", 10: "Business"}),
    "savings": ("Savings", opts("Unknown or none|Below 100 DM|100 to <500 DM|500 to <1000 DM|1000+ DM")),
    "employment_duration": ("Current employment", opts("Unemployed|Under 1 year|1 to <4 years|4 to <7 years|7+ years")),
    "installment_rate": ("Instalment (% of disposable income)", opts("35 or more|25 to <35|20 to <25|Below 20")),
    "other_debtors": ("Other debtors", opts("None|Co-applicant|Guarantor")),
    "present_residence": ("Time at residence", opts("Under 1 year|1 to <4 years|4 to <7 years|7+ years")),
    "property": ("Most valuable property", opts("Unknown or none|Car or other|Savings agreement / life insurance|Real estate")),
    "other_installment_plans": ("Other instalment plans", opts("Bank|Stores|None")),
    "housing": ("Housing", opts("Free|Rent|Own")),
    "number_credits": ("Credits at this bank", opts("1|2-3|4-5|6 or more")),
    "job": ("Job", opts("Unemployed / unskilled non-resident|Unskilled resident|Skilled|Manager / self-employed / highly qualified")),
    "people_liable": ("Dependants", opts("3 or more|0 to 2")),
    "telephone": ("Landline", opts("No|Yes")),
}

with st.form("credit_form"):
    record = {
        "duration": st.number_input("Duration (months)", 4, 72, 18),
        "amount": st.number_input("Amount (transformed dataset units)", 250, 18424, 2320),
        "age": st.number_input("Age", 19, 75, 33),
    }
    for key, (label, choices) in fields.items():
        record[key] = st.selectbox(label, list(choices), format_func=choices.get)
    submitted = st.form_submit_button("Predict")

if submitted:
    try:
        label, score = predict_risk(model, record)
        if label.startswith("Bad"):
            st.error(label)
        else:
            st.success(label)
        st.metric("Model score for bad risk", f"{score:.2f}")
        st.caption("This score is not a real default probability.")
    except Exception as e:
        st.error(f"Prediction failed: {e}")

with st.expander("Model information"):
    st.write("Logistic Regression, South German Credit (UCI, CC BY 4.0), data from 1973 to 1975.")
    results = BASE / "models" / "test_results.csv"
    if results.exists():
        st.dataframe(pd.read_csv(results, index_col=0))
