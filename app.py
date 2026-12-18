
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# 1. PAGE CONFIGURATION
st.set_page_config(
    page_title="Student GPA Prediction",
    page_icon="🎓",
    layout="wide"
)

# 2. LOAD TRAINED MODEL
MODEL_PATH = (
    Path(__file__).parent
    / "model"
    / "student_gpa_model.pkl"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()

except FileNotFoundError:
    st.error("Model file not found. Please train the model first.")
    st.stop()

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# 3. APPLICATION TITLE
st.title("🎓 Student GPA Prediction System")

st.write(
    "Enter student details to predict the expected GPA."
)

st.info(
    "This application uses a trained Machine Learning "
    "regression model to predict student GPA."
)

# 4. STUDENT INPUT FORM
st.header("Enter Student Details")

with st.form("student_form"):

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Student Age",
            min_value=18,
            max_value=25,
            value=21
        )

        department = st.selectbox(
            "Department",
            [
                "Mathematics",
                "Chemistry",
                "Physics",
                "Computer Science",
                "Biology"
            ]
        )

    with col2:
        graduation_year = st.selectbox(
            "Graduation Year",
            list(range(2024, 2031)),
            index=3
        )

    submitted = st.form_submit_button(
        "Predict GPA",
        use_container_width=True
    )

# 5. GPA PREDICTION
if submitted:

    student_data = pd.DataFrame({
        "Age": [age],
        "Department": [department],
        "GraduationYear": [graduation_year]
    })

    try:
        prediction = model.predict(student_data)

        predicted_gpa = float(prediction[0])

        st.success("GPA Prediction Completed!")

        st.metric(
            label="Predicted Student GPA",
            value=f"{predicted_gpa:.2f} / 4.00"
        )

        st.write("Student Details:")

        st.dataframe(
            student_data,
            use_container_width=True
        )

    except Exception as e:
        st.error(f"Prediction Error: {e}")
