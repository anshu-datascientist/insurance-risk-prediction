from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
import pandas as pd
import joblib

from feature_engineering import build_preprocessor

df = pd.read_csv("C:\\Users\\anshu\\OneDrive\\Desktop\\ML\\insurance-risk-prediction\\data\\raw\\train.csv")

X = df.drop(["is_claim", "policy_id"], axis=1)
y = df["is_claim"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

preprocessor = build_preprocessor(df)

xgb_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42
    ))
])

xgb_model.fit(X_train, y_train)

joblib.dump(xgb_model, "models/model.pkl")



