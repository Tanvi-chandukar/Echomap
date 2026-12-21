
from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_interactions(file_path):
    """
    Load interaction data from a CSV or JSON file.
    """

    file_path = Path(file_path)

    if not file_path.is_absolute():
        file_path = PROJECT_ROOT / file_path

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        data = pd.read_csv(file_path)

    elif suffix == ".json":
        data = pd.read_json(file_path)

    else:
        raise ValueError(
            "Only CSV and JSON files are supported."
        )

    print(f"Loaded {len(data)} interaction records.")
    print(f"Columns: {list(data.columns)}")

    return data
