import joblib
from pathlib import Path
from src.features.scaling import scaling

BASE_DIR = Path(__file__).resolve().parent.parent

def apply_inference_transforms(df):
    print("inf")
    scaler = joblib.load(BASE_DIR / "artifacts/scalers/scaler.joblib")
    selector = joblib.load(BASE_DIR / "artifacts/selectors/selector.joblib")

    feature_cols = df.drop(
        columns=["unit_number", "time_cycles", "RUL", "label"],
        errors="ignore"
    ).columns

    df, _ = scaling(df, feature_cols, scaler)
    X = df[feature_cols]
    X = X.loc[:, selector.get_support()]

    return X

