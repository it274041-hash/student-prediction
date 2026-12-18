
import streamlit as st
import numpy as np
import joblib
import os

from tensorflow.keras.models import load_model

# 1. Page Configuration
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Diabetes Prediction System")
st.write("Enter your health details to predict diabetes risk.")

# 2. Model Paths
MODEL_PATH = "model/diabetes_model.keras"
SCALER_PATH = "model/scaler.pkl"

# 3. Load Model and Scaler
if not os.path.exists(MODEL_PATH):
    st.error("ANN model not found! Run train_model.py first.")
    st.stop()

if not os.path.exists(SCALER_PATH):
    st.error("Scaler not found! Run train_model.py first.")
    st.stop()

try:
    model = load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# 4. Patient Details
st.subheader("Enter Patient Details")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input(
        "Pregnancies", min_value=0, max_value=20, value=0
    )

    glucose = st.number_input(
        "Glucose Level", min_value=0.0, max_value=300.0, value=120.0
    )

    blood_pressure = st.number_input(
        "Blood Pressure", min_value=0.0, max_value=200.0, value=70.0
    )

    skin_thickness = st.number_input(
        "Skin Thickness", min_value=0.0, max_value=100.0, value=20.0
    )

with col2:
    insulin = st.number_input(
        "Insulin", min_value=0.0, max_value=1000.0, value=80.0
    )

    bmi = st.number_input(
        "BMI", min_value=0.0, max_value=80.0, value=25.0
    )

    diabetes_pedigree = st.number_input(
        "Diabetes Pedigree Function",
        min_value=0.0, max_value=3.0, value=0.5
    )

    age = st.number_input(
        "Age", min_value=1, max_value=120, value=30
    )

# 5. Prediction
if st.button("Predict Diabetes", type="primary"):

    patient_data = np.array([[
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        diabetes_pedigree,
        age
    ]], dtype=float)

    # Scale input data
    patient_scaled = scaler.transform(patient_data)

    # Predict using ANN
    prediction = model.predict(patient_scaled, verbose=0)

    probability = float(prediction[0][0])

    st.subheader("Prediction Result")

    st.metric(
        "Predicted Probability",
        f"{probability * 100:.2f}%"
    )

    if probability >= 0.5:
        st.error("Prediction: Diabetes Positive")
    else:
        st.success("Prediction: Diabetes Negative")

    st.caption(
        "This is an educational machine-learning prediction, "
        "not a medical diagnosis."
    )

