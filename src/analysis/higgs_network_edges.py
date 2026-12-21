
from pathlib import Path

import pandas as pd


# ============================================================
# ECHOMAP - HIGGS NETWORK EDGE PROCESSOR
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "higgs_activity.parquet"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "higgs_network_edges.parquet"
)


def main():

    print("=" * 60)
    print("ECHOMAP - NETWORK EDGE PROCESSOR")
    print("=" * 60)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    print("\nLoading Higgs interaction dataset...")

    data = pd.read_parquet(INPUT_FILE)

    required_columns = [
        "userA",
        "userB",
        "interaction"
    ]

    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    print(f"Loaded records: {len(data):,}")

    # Remove self-interactions.
    data = data[
        data["userA"] != data["userB"]
    ].copy()

    # Give every undirected pair a consistent endpoint order.
    # For example, (314, 2) becomes (2, 314).
    data["source_user"] = data[
        ["userA", "userB"]
    ].min(axis=1)

    data["target_user"] = data[
        ["userA", "userB"]
    ].max(axis=1)

    print("\nAggregating undirected relationships...")

    edges = (
        data.groupby(
            ["source_user", "target_user"],
            as_index=False
        )
        .agg(
            interaction_count=("interaction", "size"),
            retweets=(
                "interaction",
                lambda values: (values == "RT").sum()
            ),
            mentions=(
                "interaction",
                lambda values: (values == "MT").sum()
            ),
            replies=(
                "interaction",
                lambda values: (values == "RE").sum()
            )
        )
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    edges.to_parquet(
        OUTPUT_FILE,
        index=False
    )

    print("\nNETWORK EDGE PROCESSING COMPLETED")

    print(f"Unique undirected edges: {len(edges):,}")

    print(
        "Total interactions represented:",
        f"{edges['interaction_count'].sum():,}"
    )

    print(f"Retweets: {edges['retweets'].sum():,}")
    print(f"Mentions: {edges['mentions'].sum():,}")
    print(f"Replies: {edges['replies'].sum():,}")

    print("\nChecking edge consistency...")

    print(
        "Duplicate undirected pairs:",
        edges.duplicated(
            ["source_user", "target_user"]
        ).sum()
    )

    print(
        "Self-loops:",
        (edges["source_user"] == edges["target_user"]).sum()
    )

    print(f"\nSaved file: {OUTPUT_FILE}")

    print("\nFirst five edges:")
    print(edges.head().to_string(index=False))

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
