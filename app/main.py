# app/main.py

from fastapi import FastAPI
from app.schemas import DiabetesInput, PredictionOutput
import joblib
import numpy as np

# Load the model once at startup
model = joblib.load("model/diabetes_model.joblib")

# Diabetes class names for readability
class_names = [0, 1]

# Create FastAPI app
app = FastAPI(
    title="Diabetes Prediction API",
    description="API for predicting diabetes using FastAPI",
    version="1.0"
)

@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {"status": "API is running"}

@app.get("/info")
def model_info():
    """Basic model info"""
    return {
        "model_type": "RandomForestClassifier",
        "classes": class_names
    }

@app.post("/predict", response_model=PredictionOutput)
def predict_diabetes(data: DiabetesInput):
    """Make prediction from input features"""
    features = np.array([[data.Pregnancies, data.Glucose, data.BloodPressure, data.SkinThickness, data.Insulin, data.BMI, data.DiabetesPedigreeFunction, data.Age]])
    prediction = model.predict(features)[0]
    predicted_class = class_names[prediction]
    return {"predicted_class": predicted_class}
