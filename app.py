
import streamlit as st
import pandas as pd
import pickle
import json
import matplotlib.pyplot as plt
import seaborn as sns

@st.cache_resource
def load_resources():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('model_metadata.json', 'r') as f:
        metadata = json.load(f)
    return model, metadata

model, metadata = load_resources()

st.set_page_config(page_title="Netflix Churn Predictor", layout="centered")
st.title("🎬 Netflix Churn Predictor")
st.write("Enter customer details below to predict if they will churn.")

with st.form("prediction_form"):
    st.header("Customer Info")
    payment_options = metadata['payment_method_options']

    avg_watch_time = st.number_input("Avg Watch Time/Day (Hours)", min_value=0.0, value=2.5)
    watch_hours = st.number_input("Total Watch Hours", min_value=0.0, value=100.0)
    last_login = st.number_input("Days Since Last Login", min_value=0, value=10)
    num_profiles = st.slider("Number of Profiles", 1, 5, 2)
    payment_method = st.selectbox("Payment Method", payment_options)

    submit_btn = st.form_submit_button("Predict Churn")

if submit_btn:
    payment_encoded = payment_options.index(payment_method)
    input_data = pd.DataFrame([{
        'avg_watch_time_per_day': avg_watch_time,
        'watch_hours': watch_hours,
        'last_login_days': last_login,
        'number_of_profiles': num_profiles,
        'payment_method': payment_encoded
    }])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.divider()
    if prediction == 1:
        st.error(f"🚨 **High Risk!** likely to CHURN (Prob: {probability:.1%})")
    else:
        st.success(f"✅ **Safe.** likely to STAY (Prob: {probability:.1%})")
