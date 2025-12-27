from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd


def scaling(df, feature_cols, scaler = None):
    print("scaling")
    df = df.copy()
    if not scaler:
        scaler = StandardScaler()
        df[feature_cols] = scaler.fit_transform(df[feature_cols])
    else:
        df[feature_cols] = scaler.transform(df[feature_cols])
    return df, scaler
