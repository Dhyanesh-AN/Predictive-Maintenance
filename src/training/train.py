import argparse
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

from src.pipelines.feature_pipeline import build_training_features
from src.features.scaling import scaling
from src.features.feature_selection import feature_selection


def train(fd_id: str):
    print(f"Training started for {fd_id}")

    df = build_training_features(fd_id)

    units = df["unit_number"].unique()
    train_u, test_u = train_test_split(
        units, test_size=0.15, random_state=42
    )

    train_df = df[df["unit_number"].isin(train_u)]
    test_df = df[df["unit_number"].isin(test_u)]

    X_train = train_df.drop(columns=["unit_number", "time_cycles", "RUL", "label"])
    y_train = train_df["label"]

    X_test = test_df.drop(columns=["unit_number", "time_cycles", "RUL", "label"])
    y_test = test_df["label"]

    X_train, scaler = scaling(X_train, X_train.columns)
    X_test, _ = scaling(X_test, X_test.columns, scaler)

    X_train, selected, fs_model, selector = feature_selection(X_train, y_train)
    X_test = X_test[selected]

    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    BASE_DIR = Path(__file__).resolve().parent.parent

    # Ensure artifact dirs exist
    (BASE_DIR / "artifacts/scalers").mkdir(parents=True, exist_ok=True)
    (BASE_DIR / "artifacts/selectors").mkdir(parents=True, exist_ok=True)
    (BASE_DIR / "artifacts/models").mkdir(parents=True, exist_ok=True)

    joblib.dump(scaler, BASE_DIR / "artifacts/scalers/scaler.joblib")
    joblib.dump(selector, BASE_DIR / "artifacts/selectors/selector.joblib")
    joblib.dump(model, BASE_DIR / "artifacts/models/model.joblib")

    print(classification_report(y_test, model.predict(X_test)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Predictive Maintenance Model")
    parser.add_argument("--fd_id", required=True, help="FD dataset ID (e.g., FD001)")
    args = parser.parse_args()

    train(args.fd_id)
