
from pathlib import Path
import time

import pandas as pd
import networkx as nx
import community as community_louvain

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "higgs_activity.parquet"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

BETWEENNESS_SAMPLE_SIZE = 100


def analyse_higgs_network():
    start_time = time.time()

    print("STARTING HIGGS NETWORK ANALYSIS...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load the processed interaction data.
    data = pd.read_parquet(
        INPUT_FILE,
        columns=["userA", "userB", "interaction"]
    )

    print(f"Interactions loaded: {len(data):,}")

    # Build an undirected user interaction network.
    # Each edge connects two users who interacted.
    # Repeated interactions increase the edge weight.
    print("\nBUILDING USER NETWORK...")

    edges = (
        data[data["userA"] != data["userB"]]
        .groupby(["userA", "userB"])
        .size()
        .reset_index(name="weight")
    )

    graph = nx.Graph()

    graph.add_weighted_edges_from(
        edges.itertuples(index=False, name=None)
    )

    print(f"Network nodes: {graph.number_of_nodes():,}")
    print(f"Network edges: {graph.number_of_edges():,}")
    print(f"Connected components: {nx.number_connected_components(graph):,}")

    # 1. Degree centrality for every user.
    print("\nCALCULATING DEGREE CENTRALITY...")

    degree_centrality = nx.degree_centrality(graph)

    weighted_degree = dict(graph.degree(weight="weight"))

    # 2. Community detection using Louvain.
    print("\nDETECTING NETWORK COMMUNITIES...")
    print("This step may take a few minutes.")

    communities = community_louvain.best_partition(
        graph,
        weight="weight",
        random_state=42
    )

    number_of_communities = len(set(communities.values()))

    print(f"Communities detected: {number_of_communities:,}")

    # 3. Approximate betweenness centrality.
    print("\nCALCULATING APPROXIMATE BETWEENNESS CENTRALITY...")
    print(f"Sampling up to {BETWEENNESS_SAMPLE_SIZE} nodes.")

    sample_size = min(BETWEENNESS_SAMPLE_SIZE, graph.number_of_nodes())

    betweenness = nx.betweenness_centrality(
        graph,
        k=sample_size,
        normalized=True,
        weight=None,
        seed=42
    )

    # 4. Combine metrics into a user-level table.
    print("\nBUILDING USER METRICS...")

    user_metrics = pd.DataFrame({
        "user_id": list(graph.nodes()),
        "degree": [graph.degree(node) for node in graph.nodes()],
        "degree_centrality": [
            degree_centrality[node] for node in graph.nodes()
        ],
        "weighted_degree": [
            weighted_degree[node] for node in graph.nodes()
        ],
        "betweenness_centrality_approx": [
            betweenness.get(node, 0.0) for node in graph.nodes()
        ],
        "community_id": [
            communities[node] for node in graph.nodes()
        ]
    })

    user_metrics = user_metrics.sort_values(
        "degree_centrality",
        ascending=False
    )

    # 5. Community-level summary.
    community_summary = (
        user_metrics.groupby("community_id")
        .agg(
            user_count=("user_id", "count"),
            average_degree=("degree", "mean"),
            average_degree_centrality=("degree_centrality", "mean"),
            total_weighted_interactions=("weighted_degree", "sum")
        )
        .reset_index()
        .sort_values("user_count", ascending=False)
    )

    # 6. Top users by degree centrality.
    top_users = user_metrics.head(100).copy()

    # 7. Save outputs.
    user_metrics.to_parquet(
        OUTPUT_DIR / "higgs_user_network_metrics.parquet",
        index=False
    )

    community_summary.to_csv(
        OUTPUT_DIR / "higgs_community_summary.csv",
        index=False
    )

    top_users.to_csv(
        OUTPUT_DIR / "higgs_top_users.csv",
        index=False
    )

    # 8. Print useful results.
    print("\nNETWORK SUMMARY")
    print("----------------------------")
    print(f"Nodes: {graph.number_of_nodes():,}")
    print(f"Edges: {graph.number_of_edges():,}")
    print(f"Connected components: {nx.number_connected_components(graph):,}")
    print(f"Communities: {number_of_communities:,}")

    print("\nTOP 10 USERS BY DEGREE CENTRALITY")
    print(
        top_users[
            ["user_id", "degree", "degree_centrality",
             "betweenness_centrality_approx", "community_id"]
        ].head(10).to_string(index=False)
    )

    print("\nTOP 10 LARGEST COMMUNITIES")
    print(community_summary.head(10).to_string(index=False))

    print("\nOUTPUT FILES")
    print("- higgs_user_network_metrics.parquet")
    print("- higgs_community_summary.csv")
    print("- higgs_top_users.csv")

    print(f"\nAnalysis time: {time.time() - start_time:.2f} seconds")
    print("\nHIGGS NETWORK ANALYSIS COMPLETED")


if __name__ == "__main__":
    analyse_higgs_network()
