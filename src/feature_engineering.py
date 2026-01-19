import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

def build_preprocessor(df):
    binary_cols = [col for col in df.columns if col.startswith("is_")]
    cat_cols = df.select_dtypes(include="object").columns.drop("policy_id")
    num_cols = df.select_dtypes(exclude="object").columns.drop("is_claim")

    df[binary_cols] = df[binary_cols].replace({"Yes": 1, "No": 0})

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols)
        ]
    )

    return preprocessor
