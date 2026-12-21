
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EDGES_FILE = PROJECT_ROOT / "data" / "processed" / "higgs_network_edges.parquet"
METRICS_FILE = PROJECT_ROOT / "data" / "processed" / "higgs_user_network_metrics.parquet"

OUTPUT_DIR = PROJECT_ROOT / "data" / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# 2. LOAD THE REAL NETWORK DATA
# ---------------------------------------------------------

print("Loading Higgs network edges...")
edges = pd.read_parquet(EDGES_FILE)

print("Loading user community and network metrics...")
metrics = pd.read_parquet(METRICS_FILE)

required_edge_columns = {
    "source_user",
    "target_user",
    "interaction_count",
}

required_metric_columns = {
    "user_id",
    "community_id",
}

if not required_edge_columns.issubset(edges.columns):
    raise ValueError(
        f"Missing edge columns: {required_edge_columns - set(edges.columns)}"
    )

if not required_metric_columns.issubset(metrics.columns):
    raise ValueError(
        f"Missing user metric columns: {required_metric_columns - set(metrics.columns)}"
    )

# Convert IDs to consistent strings before joining.
edges["source_user"] = edges["source_user"].astype(str)
edges["target_user"] = edges["target_user"].astype(str)

metrics["user_id"] = metrics["user_id"].astype(str)
metrics["community_id"] = metrics["community_id"].astype(str)

# Keep one community assignment per user.
metrics = metrics[["user_id", "community_id"]].drop_duplicates(
    subset=["user_id"]
)

print(f"Network edges loaded: {len(edges):,}")
print(f"Users with community assignments: {len(metrics):,}")


# ---------------------------------------------------------
# 3. ADD COMMUNITY IDs TO BOTH ENDS OF EVERY EDGE
# ---------------------------------------------------------

edges = edges.merge(
    metrics.rename(
        columns={
            "user_id": "source_user",
            "community_id": "source_community",
        }
    ),
    on="source_user",
    how="inner",
)

edges = edges.merge(
    metrics.rename(
        columns={
            "user_id": "target_user",
            "community_id": "target_community",
        }
    ),
    on="target_user",
    how="inner",
)

# Keep edges only when both endpoints have community assignments.
edges["interaction_count"] = pd.to_numeric(
    edges["interaction_count"],
    errors="coerce",
).fillna(0)

edges = edges.dropna(
    subset=["source_community", "target_community"]
).copy()

print(f"Edges with community assignments: {len(edges):,}")


# ---------------------------------------------------------
# 4. IDENTIFY CROSS-COMMUNITY EDGES
# ---------------------------------------------------------

edges["is_cross_community"] = (
    edges["source_community"] != edges["target_community"]
)

cross_edges = edges[edges["is_cross_community"]].copy()

print(f"Cross-community edges: {len(cross_edges):,}")


# ---------------------------------------------------------
# 5. BUILD USER-LEVEL BRIDGE METRICS
# ---------------------------------------------------------

# Each undirected edge contributes one connection to each endpoint.
source_connections = edges[
    ["source_user", "target_community", "interaction_count"]
].rename(
    columns={
        "source_user": "user_id",
        "target_community": "neighbor_community",
    }
)

target_connections = edges[
    ["target_user", "source_community", "interaction_count"]
].rename(
    columns={
        "target_user": "user_id",
        "source_community": "neighbor_community",
    }
)

connections = pd.concat(
    [source_connections, target_connections],
    ignore_index=True,
)

# Add each user's own community.
connections = connections.merge(
    metrics,
    on="user_id",
    how="left",
)

connections["is_external"] = (
    connections["neighbor_community"] != connections["community_id"]
)

# Count connections by user and the community of each neighbor.
community_distribution = (
    connections.groupby(
        ["user_id", "community_id", "neighbor_community"],
        as_index=False,
    )
    .agg(
        connections_to_community=("neighbor_community", "size"),
        interactions_with_community=("interaction_count", "sum"),
    )
)

# Calculate each user's total connections and cross-community connections.
user_summary = (
    connections.groupby("user_id", as_index=False)
    .agg(
        community_id=("community_id", "first"),
        degree=("neighbor_community", "size"),
        external_connections=("is_external", "sum"),
        weighted_degree=("interaction_count", "sum"),
        external_weighted_interactions=(
            "interaction_count",
            lambda values: values[
                connections.loc[values.index, "is_external"]
            ].sum(),
        ),
        distinct_neighbor_communities=("neighbor_community", "nunique"),
    )
)

# Count how many DIFFERENT external communities each user connects to.
external_communities = (
    community_distribution[
        community_distribution["neighbor_community"]
        != community_distribution["community_id"]
    ]
    .groupby("user_id")["neighbor_community"]
    .nunique()
    .rename("external_community_count")
)

user_summary = user_summary.merge(
    external_communities,
    on="user_id",
    how="left",
)

user_summary["external_community_count"] = (
    user_summary["external_community_count"].fillna(0).astype(int)
)

# Bridge ratio: fraction of a user's observed connections outside their own community.
user_summary["bridge_ratio"] = (
    user_summary["external_connections"]
    / user_summary["degree"].replace(0, pd.NA)
).fillna(0)

# Participation coefficient:
# 1 - sum((connections to each neighbor community / total connections)^2)
community_distribution["share_of_connections"] = (
    community_distribution["connections_to_community"]
    / community_distribution.groupby("user_id")[
        "connections_to_community"
    ].transform("sum")
)

community_distribution["squared_share"] = (
    community_distribution["share_of_connections"] ** 2
)

participation = (
    community_distribution.groupby("user_id")["squared_share"]
    .sum()
    .rsub(1)
    .rename("participation_coefficient")
)

user_summary = user_summary.merge(
    participation,
    on="user_id",
    how="left",
)

user_summary["participation_coefficient"] = (
    user_summary["participation_coefficient"].fillna(0)
)

# Rank users with more external connections first.
# The other columns help break ties.
user_summary = user_summary.sort_values(
    by=[
        "external_connections",
        "external_community_count",
        "participation_coefficient",
    ],
    ascending=[False, False, False],
).reset_index(drop=True)

user_summary.insert(
    0,
    "bridge_rank",
    range(1, len(user_summary) + 1),
)

# A user is included in the bridge ranking if they have at least one
# observed connection outside their own assigned community.
bridge_users = user_summary[
    user_summary["external_connections"] > 0
].copy()

print(f"Users analysed: {len(user_summary):,}")
print(f"Users with cross-community connections: {len(bridge_users):,}")


# ---------------------------------------------------------
# 6. BUILD COMMUNITY-TO-COMMUNITY CONNECTION SUMMARY
# ---------------------------------------------------------

# Canonical community pairs prevent A-B and B-A being counted separately.
cross_edges["community_pair"] = cross_edges.apply(
    lambda row: tuple(
        sorted(
            [
                row["source_community"],
                row["target_community"],
            ]
        )
    ),
    axis=1,
)

cross_edges["community_a"] = cross_edges["community_pair"].str[0]
cross_edges["community_b"] = cross_edges["community_pair"].str[1]

community_links = (
    cross_edges.groupby(
        ["community_a", "community_b"],
        as_index=False,
    )
    .agg(
        connecting_user_pairs=("interaction_count", "size"),
        total_interactions=("interaction_count", "sum"),
    )
    .sort_values(
        by=["total_interactions", "connecting_user_pairs"],
        ascending=False,
    )
    .reset_index(drop=True)
)

community_links.insert(
    0,
    "link_rank",
    range(1, len(community_links) + 1),
)

print(f"Community-to-community links: {len(community_links):,}")


# ---------------------------------------------------------
# 7. SAVE THE ANALYSIS RESULTS
# ---------------------------------------------------------

all_users_file = OUTPUT_DIR / "higgs_bridge_user_metrics.csv"
bridge_users_file = OUTPUT_DIR / "higgs_top_bridge_users.csv"
community_links_file = OUTPUT_DIR / "higgs_community_links.csv"

user_summary.to_csv(all_users_file, index=False)
bridge_users.to_csv(bridge_users_file, index=False)
community_links.to_csv(community_links_file, index=False)

print("\nBRIDGE ANALYSIS COMPLETED SUCCESSFULLY.")
print(f"All user metrics: {all_users_file}")
print(f"Bridge user rankings: {bridge_users_file}")
print(f"Community links: {community_links_file}")

print("\nTOP 10 POTENTIAL BRIDGE USERS:")
print(
    bridge_users[
        [
            "bridge_rank",
            "user_id",
            "community_id",
            "degree",
            "external_connections",
            "external_community_count",
            "bridge_ratio",
            "participation_coefficient",
        ]
    ].head(10).to_string(index=False)
)

print("\nTOP 10 COMMUNITY-TO-COMMUNITY LINKS:")
print(community_links.head(10).to_string(index=False))

