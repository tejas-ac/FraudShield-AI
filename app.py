import joblib
import numpy as np
import pandas as pd
import streamlit as st
from db import init_db, save_transaction, get_history, init_cases, get_review_cases, update_case

model = joblib.load("rf_model.pkl")
scaler = joblib.load("scaler.pkl")
THRESHOLD = 0.3

@st.cache_data
def load_data():
    return pd.read_csv("creditcard.csv")

df = load_data()
init_db()
init_cases()

st.title("FraudShield AI")
st.write("Dataset ka asli transaction replay karo aur fraud risk dekho.")

choice = st.radio("Example type", ["Random legit", "Random fraud"])

if st.button("Replay transaction"):
    label = 0 if choice == "Random legit" else 1
    row = df[df["Class"] == label].sample(1)
    X = row.drop("Class", axis=1)

    score = model.predict_proba(scaler.transform(X.values))[0][1]
    decision = "Needs Review" if score >= THRESHOLD else "Low Risk"
    save_transaction(float(row["Amount"].iloc[0]), label, float(score), decision)

    st.write("Amount:", float(row["Amount"].iloc[0]))
    st.write("Asli label:", "Fraud" if label == 1 else "Legit")
    st.metric("Fraud probability", f"{score:.2%}")

    if score >= THRESHOLD:
        st.error("Needs Review")
    else:
        st.success("Low Risk")
st.divider()
st.subheader("History")
history = get_history()
if history:
    hist_df = pd.DataFrame(
        history,
        columns=["ID", "Amount", "Asli label", "Score", "Decision", "Time"],
    )
    hist_df["Asli label"] = hist_df["Asli label"].map({0: "Legit", 1: "Fraud"})
    hist_df["Score"] = hist_df["Score"].round(4)
    st.dataframe(hist_df)
else:
    st.write("Abhi koi history nahi hai.")
st.divider()
st.subheader("Investigation Centre")

cases = get_review_cases()
if cases:
    options = {f"Txn #{c[0]} | Amount {c[1]} | Score {c[2]:.2f} | {c[3]}": c for c in cases}
    picked = st.selectbox("Case chuno", list(options.keys()))
    c = options[picked]

    statuses = ["Open", "Under Review", "Confirmed Fraud", "False Alarm"]
    new_status = st.selectbox("Status", statuses, index=statuses.index(c[3]))
    new_notes = st.text_area("Notes", value=c[4])

    if st.button("Save case"):
        update_case(c[0], new_status, new_notes)
        st.success("Case save ho gaya!")
        st.rerun()
else:
    st.write("Abhi koi 'Needs Review' case nahi hai. Random fraud replay karo.")