# app/schemas.py

from pydantic import BaseModel
from typing import List

#Diabetes Detection schema
class DiabetesInput(BaseModel):
    Pregnancies: int
    Glucose: int
    BloodPressure: int
    SkinThickness: int
    Insulin: int
    BMI: float
    DiabetesPedigreeFunction: float
    Age: int

# Output schema for /predict
class PredictionOutput(BaseModel):
    predicted_class: int
