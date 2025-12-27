import pandas as pd
import numpy as np

def label_three_class(df, col, q1=30, q2=80):
    print("label")
    if "label" in df.columns and not df["label"].isna().all():
        return df

    df = df.copy()

    conditions = [
        df[col] > q2,
        (df[col] <= q2) & (df[col] > q1),
        df[col] <= q1
    ]

    df["label"] = np.select(conditions, [0, 1, 2])
    return df
