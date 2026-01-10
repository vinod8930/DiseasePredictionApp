# ==========================================
# Disease Prediction App using Streamlit
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler

# ---- Page Configuration ----
st.set_page_config(page_title="Disease Prediction", page_icon="🩺", layout="wide")

# ---- Load Model and Dataset ----
@st.cache_resource
def load_assets():
    model = load_model("disease_prediction_model.keras")   # OR .h5 if you saved .h5
    data = pd.read_csv("C:/Users/vinod/Desktop/DiseasePrediction/Uploaded_Disease_Dataset_modified.csv")
    return model, data


model, data = load_assets()

# ---- App Title ----
st.title("🩺 Disease Prediction using Deep Learning")
st.write("""
### AI-Driven Clinical Decision Support Tool  
This app predicts diseases using blood parameters — powered by your deep learning model.
""")

mode = st.radio("Choose Input Mode:", ["🧬 Select from Dataset", "✍️ Manual Entry"], horizontal=True)

disease_labels = ["Anemia", "Diabetes", "Healthy", "Thalasse", "Thromboc"]

# ---- Initialize Scaler ----
scaler = StandardScaler()
X_features = data.drop(columns=["Patient_ID", "Disease"])
scaler.fit(X_features)

# ======================================
# MODE 1: SELECT EXISTING PATIENT
# ======================================
if mode == "🧬 Select from Dataset":

    st.sidebar.header("📋 Patient Selection")
    patient_ids = data["Patient_ID"].tolist()
    selected = st.sidebar.selectbox("Select Patient ID", patient_ids)

    row = data[data["Patient_ID"] == selected].iloc[0]
    values = row.drop(["Patient_ID", "Disease"]).values.reshape(1, -1)
    actual = row["Disease"]

    st.subheader("👤 Patient Information")
    st.write(f"**Patient ID:** {selected}")
    st.write(f"**Actual Disease:** {actual}")

    if st.button("🔍 Predict from Dataset"):
        scaled = scaler.transform(values)
        pred = model.predict(scaled)
        cls = np.argmax(pred)
        predicted = disease_labels[cls]

        st.success(f"🧠 Predicted Disease: **{predicted}**")

# ======================================
# MODE 2: MANUAL INPUT
# ======================================
else:
    st.sidebar.header("🧾 Enter Blood Parameters")

    parameters = list(X_features.columns)  # FIX: uses correct column names

    user_vals = []
    for p in parameters:
        val = st.sidebar.number_input(p, step=0.01)
        user_vals.append(val)

    if st.button("🧠 Predict Manually"):
        arr = np.array(user_vals).reshape(1, -1)
        scaled = scaler.transform(arr)
        pred = model.predict(scaled)
        cls = np.argmax(pred)
        predicted = disease_labels[cls]

        st.success(f"🩺 Predicted Disease: **{predicted}**")

st.caption("Developed by Vinod Penkey | VIT-AP University | Deep Learning + Streamlit Project")
