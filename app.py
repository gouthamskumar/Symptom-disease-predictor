import streamlit as st
import pickle
from predict import predict_disease

with open("models/symptom_columns.pkl", "rb") as f:
    symptom_columns = pickle.load(f)

st.set_page_config(
    page_title="Disease Prediction System",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Disease Prediction System")

st.write(
    "Select your symptoms and predict the most likely disease."
)

selected_symptoms = st.multiselect(
    "Choose Symptoms",
    symptom_columns
)

if st.button("Predict Disease"):

    if len(selected_symptoms) == 0:
        st.warning("Please select at least one symptom.")
    else:

        result = predict_disease(selected_symptoms)

        st.success(
            f"Predicted Disease: {result['disease']}"
        )

        st.subheader("Description")
        st.write(result["description"])

        st.subheader("Precautions")

        for precaution in result["precautions"]:
            st.write(f"✅ {precaution}")