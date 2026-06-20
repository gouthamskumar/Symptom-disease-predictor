import pandas as pd
import numpy as np
import pickle
import re

# Load model files
with open("models/best_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("models/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

with open("models/symptom_columns.pkl", "rb") as f:
    symptom_columns = pickle.load(f)

# Load disease info
desc_df = pd.read_csv("dataset/symptom_Description.csv")
prec_df = pd.read_csv("dataset/symptom_precaution.csv")


def normalize(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


desc_lookup = {
    normalize(d.strip()): t
    for d, t in zip(
        desc_df["Disease"],
        desc_df["Description"]
    )
}

prec_cols = [c for c in prec_df.columns if c != "Disease"]

prec_lookup = {}

for _, row in prec_df.iterrows():
    key = normalize(row["Disease"].strip())
    prec_lookup[key] = [
        row[c]
        for c in prec_cols
        if pd.notna(row[c])
    ]


def predict_disease(symptoms):

    input_data = pd.DataFrame(
        [np.zeros(len(symptom_columns), dtype=int)],
        columns=symptom_columns
    )

    for symptom in symptoms:
        if symptom in symptom_columns:
            input_data[symptom] = 1

    prediction = model.predict(input_data)[0]

    disease = le.inverse_transform([prediction])[0]

    key = normalize(disease)

    return {
        "disease": disease,
        "description": desc_lookup.get(
            key,
            "No description available"
        ),
        "precautions": prec_lookup.get(
            key,
            []
        )
    }