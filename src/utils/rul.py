import pandas as pd

def add_rul(df):
    print("rul")
    if "RUL" in df.columns and not df["RUL"].isna().all():
        return df

    max_cycles = df.groupby("unit_number")["time_cycles"].transform("max")
    df["RUL"] = max_cycles - df["time_cycles"]
    return df
