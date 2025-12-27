import pandas as pd
import numpy as np

def add_delta_features(df, sensor_cols):
    print("delta")
    df = df.copy()
    for col in sensor_cols:
        df[f"{col}_delta"] = (
            df.groupby("unit_number")[col]
              .diff()
        )
    
    df.fillna(0, inplace=True)
    
    return df
