
import pandas as pd

def build_feature_store(df, user_col="MSISDN/Number"):
    """Aggregate numeric features at user level."""
    df = df.copy()

    if user_col not in df.columns:
        raise ValueError(f"Required column missing: {user_col}")

    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    # Exclude user ID from aggregation
    numeric_cols = [col for col in numeric_cols if col != user_col]

    features = df.groupby(user_col)[numeric_cols].mean().reset_index()

    return features
