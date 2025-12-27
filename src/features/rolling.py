import pandas as pd
import numpy as np

def add_rolling_stats(df, feature_cols, window_sizes=(5, 10), min_periods=1):
    print("rolling")
    df = df.copy()
    grouped = df.groupby("unit_number", group_keys=False)

    new_features = {}

    for window in window_sizes:
        for col in feature_cols:
            roll = grouped[col].rolling(
                window=window, min_periods=min_periods
            )

            new_features[f"{col}_roll_mean_{window}"] = (
                roll.mean().reset_index(level=0, drop=True)
            )

            new_features[f"{col}_roll_std_{window}"] = (
                roll.std().reset_index(level=0, drop=True)
            )

    # Add all columns at once (prevents fragmentation)
    df = pd.concat([df, pd.DataFrame(new_features, index=df.index)], axis=1)

    # Replace NaNs from std (single-point windows)
    df.fillna(0, inplace=True)

    return df
