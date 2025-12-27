import yaml
from pathlib import Path
import pandas as pd

def get_columns():
    print("columns")
    BASE_DIR = Path(__file__).resolve().parent.parent.parent
    METADATA_PATH = BASE_DIR / "data" / "metadata.yaml"

    with open(METADATA_PATH, "r") as f:
        schema = yaml.safe_load(f)

    return schema['columns']['all']

def load_fd(fd_id, col_names):
    print("lfd")
    BASE_DIR = Path(__file__).resolve().parent.parent.parent
    DATA_PATH = BASE_DIR / "data" / "raw"
    FILE_PATH = DATA_PATH / f"train_{fd_id}.txt"
    
    if not FILE_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {FILE_PATH}")
        
    return pd.read_csv(
        FILE_PATH,
        sep=r"\s+",
        header=None,
        names=col_names
    )
