import yaml
from pathlib import Path
from src.features.delta import add_delta_features
from src.features.rolling import add_rolling_stats
from src.features.scaling import scaling
from src.features.feature_selection import feature_selection
from src.features.label import label_three_class
from src.utils.io import load_fd, get_columns
from src.utils.rul import add_rul

def build_training_features(fd_id):
    print("build_f")
    BASE_DIR = Path(__file__).resolve().parent.parent
    config = yaml.safe_load(open(BASE_DIR / "config" / "features.yaml"))

    columns = get_columns()
    sensor_cols = columns[5:]

    df = load_fd(fd_id, columns)
    df = df.sort_values(["unit_number", "time_cycles"])
    df = add_rul(df)

    if config["delta"]:
        df = add_delta_features(df, sensor_cols)

    rolling_features = sensor_cols + [f"{c}_delta" for c in sensor_cols]
    if config["rolling"]["enabled"]:
        df = add_rolling_stats(
            df,
            rolling_features,
            config["rolling"]["windows"]
        )

    df = label_three_class(df, "RUL")
    return df

