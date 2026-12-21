
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "higgs" / "higgs-activity_time.txt.gz"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


def load_higgs_data():
    print("LOADING HIGGS TWITTER DATASET...")

    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {RAW_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Read the four whitespace-separated columns directly from gzip.
    data = pd.read_csv(
        RAW_FILE,
        sep=r"\s+",
        header=None,
        names=["userA", "userB", "timestamp", "interaction"],
        compression="gzip"
    )

    print(f"Records loaded: {len(data):,}")

    # Validate the dataset.
    allowed_types = {"RT", "MT", "RE"}

    if data.isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if not data["interaction"].isin(allowed_types).all():
        raise ValueError("Unexpected interaction type found.")

    data["timestamp"] = pd.to_numeric(
        data["timestamp"], errors="raise"
    )

    # Convert Unix seconds into readable UTC timestamps.
    data["timestamp_utc"] = pd.to_datetime(
        data["timestamp"], unit="s", utc=True
    )

    # Preserve the original observed interaction direction.
    data["actor_user"] = data["userA"].astype(str)
    data["target_user"] = data["userB"].astype(str)

    # For retweets, information flows from the original
    # user (userB) to the retweeting user (userA).
    is_retweet = data["interaction"] == "RT"

    data["information_source_user"] = pd.NA
    data["information_receiver_user"] = pd.NA

    data.loc[is_retweet, "information_source_user"] = (
        data.loc[is_retweet, "userB"].astype(str)
    )

    data.loc[is_retweet, "information_receiver_user"] = (
        data.loc[is_retweet, "userA"].astype(str)
    )

    # Save the processed dataset.
    output_file = OUTPUT_DIR / "higgs_activity.parquet"
    data.to_parquet(output_file, index=False)

    # Create an interaction-type summary.
    summary = (
        data.groupby("interaction")
        .agg(
            interaction_count=("interaction", "size"),
            unique_actors=("actor_user", "nunique"),
            unique_targets=("target_user", "nunique")
        )
        .reset_index()
    )

    summary_file = OUTPUT_DIR / "higgs_interaction_summary.csv"
    summary.to_csv(summary_file, index=False)

    print("\nINTERACTION SUMMARY")
    print(summary.to_string(index=False))

    print("\nTIMESTAMP RANGE")
    print("First:", data["timestamp_utc"].min())
    print("Last: ", data["timestamp_utc"].max())

    print("\nUNIQUE USERS")
    print(
        len(
            set(data["userA"].astype(str))
            | set(data["userB"].astype(str))
        )
    )

    print("\nHIGGS DATA LOADING COMPLETED")
    print(f"Processed dataset: {output_file}")
    print(f"Summary file: {summary_file}")

    return data


if __name__ == "__main__":
    load_higgs_data()
