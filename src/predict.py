# filename: main.py

from fastapi import FastAPI
from pydantic import BaseModel

# 1️⃣ Create FastAPI app instance
app = FastAPI()

# 2️⃣ Define request model
class PredictRequest(BaseModel):
    policy_tenure: float
    age_of_car: float
    age_of_policyholder: float
    population_density: int
    fuel_type: str
    airbags: int

# 3️⃣ Example fuel_type encoding (if your model needs numbers)
fuel_type_encoding = {
    "Petrol": 0,
    "Diesel": 1,
    "CNG": 2
}

# 4️⃣ Dummy model for demonstration
class DummyModel:
    def predict(self, X):
        # just sum of features as dummy prediction
        return [sum(X[0])]

model = DummyModel()

# 5️⃣ Define /predict endpoint
@app.post("/predict")
def predict(data: PredictRequest):
    try:
        # Convert fuel_type to numeric
        fuel = fuel_type_encoding.get(data.fuel_type, -1)
        if fuel == -1:
            return {"error": f"Unknown fuel_type: {data.fuel_type}"}

        # Prepare features for the model
        features = [
            data.policy_tenure,
            data.age_of_car,
            data.age_of_policyholder,
            data.population_density,
            fuel,
            data.airbags
        ]

        prediction = model.predict([features])
        return {"prediction": prediction[0]}

    except Exception as e:
        return {"error": str(e)}
