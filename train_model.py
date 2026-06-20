import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import os

os.makedirs("models", exist_ok=True)
# Load dataset
dataset_df = pd.read_csv("dataset/dataset.csv")

dataset_df["Disease"] = dataset_df["Disease"].str.strip()

symptom_cols = [c for c in dataset_df.columns if c != "Disease"]

for col in symptom_cols:
    dataset_df[col] = dataset_df[col].astype(str).str.strip()

# Create binary symptom matrix
melted = dataset_df[symptom_cols].stack().dropna()
all_symptoms = sorted(melted.unique())

X = pd.DataFrame(
    0,
    index=dataset_df.index,
    columns=all_symptoms,
    dtype=int
)

for col in symptom_cols:
    for idx, val in dataset_df[col].items():
        if pd.notna(val):
            X.at[idx, val] = 1

# Encode disease labels
le = LabelEncoder()
y = le.fit_transform(dataset_df["Disease"])

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# Save files
with open("models/best_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("models/label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

with open("models/symptom_columns.pkl", "wb") as f:
    pickle.dump(all_symptoms, f)

print("Model saved successfully!")