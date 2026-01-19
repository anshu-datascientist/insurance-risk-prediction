# Insurance Risk Prediction System

## Overview
This project implements an **end-to-end, production-ready machine learning system** to predict the probability of an insurance claim based on policyholder, vehicle, and risk-related attributes.  
The system is designed to support **insurance underwriting and risk-based pricing** by providing **interpretable, calibrated risk scores** via a REST API.

The solution follows a **full ML lifecycle**, including data validation, feature engineering, model training, explainability, API-based inference, and Dockerized deployment.

---

## Business Problem
Traditional insurance pricing models rely on static demographic rules and linear assumptions, which often fail to capture complex, non-linear risk patterns.

**Goal:**  
Predict whether an insurance policy is likely to result in a claim (`is_claim = 1`) to enable:
- Risk-aware underwriting decisions  
- Improved pricing strategies  
- Early identification of high-risk policies  

---

## Dataset
- **Source:** Kaggle – Vehicle Insurance Claim Prediction dataset  
- **Records:** ~58,000 policies  
- **Target Variable:** `is_claim` (binary: 0 = No Claim, 1 = Claim)

### Feature Categories
- Policy details (policy tenure)
- Driver attributes (age of policyholder)
- Vehicle characteristics (age, engine specs, dimensions)
- Safety features (airbags, ABS, ESC, etc.)
- Geographic indicators (population density, area cluster)

> Note: Raw data files are excluded from this repository to follow best practices.

---

## System Architecture

Raw Data
↓
Data Validation
↓
Feature Engineering
↓
Model Training (Baseline → XGBoost)
↓
Model Evaluation & Explainability (SHAP)
↓
FastAPI Inference Service
↓
Dockerized Deployment


---

## Feature Engineering
- Removed identifier columns to prevent data leakage (`policy_id`)
- Encoded categorical variables using One-Hot Encoding
- Converted binary Yes/No features to 1/0
- Preserved numeric features for both linear and tree-based models

Feature engineering decisions were guided by **insurance domain logic** and explainability requirements.

---

## Modeling Approach

### Models Used
| Model | Purpose |
|-----|--------|
| Logistic Regression | Baseline actuarial-style benchmark |
| XGBoost Classifier | Production-grade non-linear risk model |

### Evaluation Metrics
- **ROC-AUC** (primary metric due to class imbalance)
- Precision, Recall, F1-score
- Probability calibration analysis

> XGBoost significantly outperformed the baseline in discriminative power while maintaining stable calibration.

---

## Explainability (SHAP)
To meet regulatory and business transparency requirements:
- SHAP was used to identify global and local risk drivers
- Key contributors include vehicle age, policy tenure, and safety features
- Explainability supports trust and compliance in underwriting decisions

---

## API Inference Service

The trained model is exposed via a **FastAPI REST service**.

### Endpoint


### Example Request
```json
{
  "policy_tenure": 0.5,
  "age_of_car": 0.2,
  "age_of_policyholder": 0.4,
  "population_density": 30000,
  "fuel_type": "Petrol",
  "airbags": 2
}
### Example Response
{
  "claim_probability": 0.27,
  "risk_category": "Medium"
}

### Swagger UI available at 

http://127.0.0.1:8000/docs


