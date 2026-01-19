
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
import joblib
import pandas as pd

df = pd.read_csv("C:\\Users\\anshu\\OneDrive\\Desktop\\ML\\insurance-risk-prediction\\data\\raw\\train.csv")
X = df.drop(["is_claim", "policy_id"], axis=1)
y = df["is_claim"]

model = joblib.load("models/model.pkl")
y_prob = model.predict_proba(X)[:, 1]

prob_true, prob_pred = calibration_curve(y, y_prob, n_bins=10)

plt.plot(prob_pred, prob_true, marker="o")
plt.plot([0,1], [0,1], linestyle="--")
plt.xlabel("Predicted Probability")
plt.ylabel("Observed Frequency")
plt.title("Calibration Curve")
plt.show()
