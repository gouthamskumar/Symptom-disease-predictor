# Symptom Predictor

A machine learning application that predicts diseases based on selected symptoms, built with scikit-learn and Streamlit.

## Features

- Multi-symptom selection for disease prediction
- Disease descriptions and recommended precautions
- Random Forest classifier trained on a curated symptom dataset

## Requirements

- Python 3.10+
- streamlit
- scikit-learn
- pandas
- numpy

## Setup

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Usage

1. Run `train_model.py` once to generate trained model artifacts in `models/`.
2. Launch the app with `streamlit run app.py`.
3. Select one or more symptoms from the dropdown and click **Predict Disease**.

## Project Structure

```
Project/
├── app.py              # Streamlit application
├── predict.py          # Prediction logic
├── train_model.py      # Model training script
├── dataset/            # Source CSV files
└── models/             # Trained model artifacts (generated)
```
