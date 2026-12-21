
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "higgs_activity.parquet"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


def analyse_higgs_temporal():
    print("STARTING HIGGS TEMPORAL ANALYSIS...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Processed Higgs dataset not found: {INPUT_FILE}"
        )

    data = pd.read_parquet(INPUT_FILE)

    # Ensure timestamps are interpreted as UTC.
    data["timestamp_utc"] = pd.to_datetime(
        data["timestamp_utc"], utc=True
    )

    # Create hourly and daily time windows.
    data["hour"] = data["timestamp_utc"].dt.floor("h")
    data["date"] = data["timestamp_utc"].dt.date.astype(str)

    # 1. Overall hourly interaction activity.
    hourly = (
        data.groupby("hour")
        .size()
        .reset_index(name="interaction_count")
        .sort_values("hour")
    )

    hourly["interactions_per_hour"] = hourly["interaction_count"]

    # 2. Hourly activity split by interaction type.
    hourly_by_type = (
        data.groupby(["hour", "interaction"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
        .sort_values("hour")
    )

    # Ensure all three interaction types are represented.
    for interaction_type in ["RT", "MT", "RE"]:
        if interaction_type not in hourly_by_type.columns:
            hourly_by_type[interaction_type] = 0

    # 3. Daily activity summary.
    daily = (
        data.groupby(["date", "interaction"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
        .sort_values("date")
    )

    for interaction_type in ["RT", "MT", "RE"]:
        if interaction_type not in daily.columns:
            daily[interaction_type] = 0

    daily["total_interactions"] = (
        daily["RT"] + daily["MT"] + daily["RE"]
    )

    # 4. Calculate global time gaps between retweet events.
    retweets = (
        data[data["interaction"] == "RT"]
        .sort_values("timestamp_utc")
        .copy()
    )

    retweets["gap_seconds"] = (
        retweets["timestamp_utc"]
        .diff()
        .dt.total_seconds()
    )

    # 5. Calculate hourly retweet velocity.
    retweet_hourly = (
        retweets.groupby("hour")
        .size()
        .reset_index(name="retweets_per_hour")
        .sort_values("hour")
    )

    # 6. Overall statistics.
    total_interactions = len(data)
    total_retweets = len(retweets)

    first_time = data["timestamp_utc"].min()
    last_time = data["timestamp_utc"].max()

    duration_hours = (
        last_time - first_time
    ).total_seconds() / 3600

    overall_rate = (
        total_interactions / duration_hours
        if duration_hours > 0 else 0
    )

    retweet_rate = (
        total_retweets / duration_hours
        if duration_hours > 0 else 0
    )

    print("\nOVERALL TEMPORAL STATISTICS")
    print(f"Total interactions: {total_interactions:,}")
    print(f"Total retweets: {total_retweets:,}")
    print(f"Observation duration: {duration_hours:.2f} hours")
    print(f"Average interactions per hour: {overall_rate:.2f}")
    print(f"Average retweets per hour: {retweet_rate:.2f}")

    print("\nRETWEET TIME GAP STATISTICS")
    print(
        retweets["gap_seconds"].describe().round(2).to_string()
    )

    # Save all outputs.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    hourly.to_csv(
        OUTPUT_DIR / "higgs_hourly_activity.csv",
        index=False
    )

    hourly_by_type.to_csv(
        OUTPUT_DIR / "higgs_hourly_by_type.csv",
        index=False
    )

    daily.to_csv(
        OUTPUT_DIR / "higgs_daily_activity.csv",
        index=False
    )

    retweet_hourly.to_csv(
        OUTPUT_DIR / "higgs_retweet_velocity.csv",
        index=False
    )

    retweets[
        ["userA", "userB", "timestamp_utc", "gap_seconds"]
    ].to_csv(
        OUTPUT_DIR / "higgs_retweet_time_gaps.csv",
        index=False
    )

    print("\nTEMPORAL ANALYSIS COMPLETED")
    print("Generated files:")
    print("- higgs_hourly_activity.csv")
    print("- higgs_hourly_by_type.csv")
    print("- higgs_daily_activity.csv")
    print("- higgs_retweet_velocity.csv")
    print("- higgs_retweet_time_gaps.csv")


if __name__ == "__main__":
    analyse_higgs_temporal()
