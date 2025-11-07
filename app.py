# ==========================================
# Disease Prediction App using Streamlit
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# ---- Page Configuration ----
st.set_page_config(page_title="Disease Prediction", page_icon="🩺", layout="wide")

# ---- Load Model and Dataset ----
@st.cache_resource
def load_assets():
    model = load_model("disease_prediction_model.h5")
    data = pd.read_csv("Blood_samples_with_ID.csv")
    return model, data

model, data = load_assets()

# ---- App Title ----
st.title("🩺 Disease Prediction using Deep Learning")
st.write("""
### AI-Driven Clinical Decision Support Tool  
This app predicts **five diseases** using **25 blood parameters** — powered by your deep learning model.
""")

# ---- Select Mode ----
mode = st.radio("Choose Input Mode:", ["🧬 Select from Dataset", "✍️ Manual Entry"], horizontal=True)

# ---- Common Setup ----
disease_labels = ["Anemia", "Diabetes", "Healthy", "Thalasse", "Thromboc"]

# ---- Initialize Scaler ----
scaler = StandardScaler()
X_features = data.drop(columns=["Patient_ID", "Disease"])
scaler.fit(X_features)

# ======================================
# 🧬 MODE 1: SELECT EXISTING PATIENT
# ======================================
if mode == "🧬 Select from Dataset":
    st.sidebar.header("📋 Patient Selection")
    patient_ids = data["Patient_ID"].tolist()
    selected_patient = st.sidebar.selectbox("Select Patient ID", patient_ids)

    # Fetch patient data
    patient_row = data[data["Patient_ID"] == selected_patient].iloc[0]
    patient_values = patient_row.drop(labels=["Patient_ID", "Disease"]).values.reshape(1, -1)
    actual_disease = patient_row["Disease"]

    st.subheader("👤 Patient Information")
    col1, col2 = st.columns(2)
    col1.metric(label="Patient ID", value=selected_patient)
    col2.metric(label="Actual Disease", value=actual_disease)

    st.divider()
    st.subheader("🧫 Blood Test Parameters")
    st.dataframe(patient_row.drop(labels=["Patient_ID", "Disease"]).to_frame().rename(columns={selected_patient: "Value"}))

    if st.button("🔍 Predict from Dataset"):
        scaled = scaler.transform(patient_values)
        pred = model.predict(scaled)
        pred_class = np.argmax(pred, axis=1)[0]
        predicted_disease = disease_labels[pred_class]

        st.success(f"🧠 Predicted Disease: **{predicted_disease}**")

        st.subheader("📊 Prediction Confidence")
        conf_df = pd.DataFrame(pred.T, index=disease_labels, columns=["Probability"])
        st.bar_chart(conf_df)
        st.dataframe(conf_df.style.format({"Probability": "{:.2%}"}))

        st.info(f"✅ Actual Disease: **{actual_disease}** | 🔍 Predicted: **{predicted_disease}**")

# ======================================
# ✍️ MODE 2: MANUAL ENTRY
# ======================================
else:
    st.sidebar.header("🧾 Enter Patient Blood Parameters")

    parameters = [
        "Glucose", "Cholesterol", "Hemoglobin", "Platelets", "White Blood Cells",
        "Red Blood Cells", "Hematocrit", "Mean Corpuscular Volume",
        "Mean Corpuscular Hemoglobin", "Mean Corpuscular Hemoglobin Concentration",
        "Insulin", "BMI", "Systolic Blood Pressure", "Diastolic Blood Pressure",
        "Triglycerides", "HbA1c", "LDL Cholesterol", "HDL Cholesterol", "ALT",
        "AST", "Heart Rate", "Creatinine", "Troponin", "C-reactive Protein"
    ]

    col1, col2, col3 = st.columns(3)
    user_input = []
    for i, param in enumerate(parameters):
        if i % 3 == 0:
            val = col1.number_input(param, step=0.01)
        elif i % 3 == 1:
            val = col2.number_input(param, step=0.01)
        else:
            val = col3.number_input(param, step=0.01)
        user_input.append(val)

    if st.button("🧠 Predict from Manual Input"):
        input_arr = np.array(user_input).reshape(1, -1)
        scaled_input = scaler.transform(input_arr)

        pred = model.predict(scaled_input)
        pred_class = np.argmax(pred, axis=1)[0]
        predicted_disease = disease_labels[pred_class]

        st.success(f"🩺 Predicted Disease: **{predicted_disease}**")

        conf_df = pd.DataFrame(pred.T, index=disease_labels, columns=["Probability"])
        st.subheader("📈 Prediction Confidence")
        st.bar_chart(conf_df)
        st.dataframe(conf_df.style.format({"Probability": "{:.2%}"}))

st.divider()
st.caption("Developed by Vinod Penkey | VIT-AP University | Deep Learning + Streamlit Project")
