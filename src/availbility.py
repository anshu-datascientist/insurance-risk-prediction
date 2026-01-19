import shap
import joblib
import pandas as pd

df = pd.read_csv("data/raw/train.csv")
X = df.drop(["is_claim", "policy_id"], axis=1)

model = joblib.load("models/model.pkl")

explainer = shap.Explainer(model.named_steps["classifier"])
X_transformed = model.named_steps["preprocessor"].transform(X)

shap_values = explainer(X_transformed)

shap.summary_plot(shap_values, show=False)
