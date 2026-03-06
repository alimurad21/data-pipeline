import pandas as pd
from sklearn.preprocessing import StandardScaler

def clean_data(df, numeric_cols, categorical_cols):

    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].mean())

    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    return df


def transform_data(df, numeric_cols, categorical_cols):

    # One-hot encoding
    df = pd.get_dummies(df, columns=categorical_cols)

    # Scaling
    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    return df