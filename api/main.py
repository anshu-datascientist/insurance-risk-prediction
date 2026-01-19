from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI(title="Insurance Risk Prediction API")

model = joblib.load("models/model.pkl")

@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])
    probability = model.predict_proba(df)[0][1]

    return {
        "claim_probability": round(float(probability), 4),
        "risk_category": (
            "High" if probability > 0.6 else
            "Medium" if probability > 0.3 else
            "Low"
        )
    }


#POST /predict
{
  "policy_tenure": 0.5,
  "age_of_car": 0.2,
  "age_of_policyholder": 0.4,
  "population_density": 30000,
  "fuel_type": "Petrol",
  "airbags": 2
}
