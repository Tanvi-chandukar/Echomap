
from pathlib import Path

import streamlit as st
import pandas as pd
import psycopg
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EchoMap | Information Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background-color: #F5F3EF;
    }

    [data-testid="stSidebar"] {
        background-color: #202B29;
    }

    [data-testid="stSidebar"] * {
        color: #F5F3EF;
    }

    .main-title {
        color: #263632;
        font-size: 34px;
        font-weight: 800;
        margin-bottom: 0;
    }

    .subtitle {
        color: #777D77;
        font-size: 14px;
        margin-bottom: 25px;
    }

    .metric-card {
        background-color: white;
        border: 1px solid #E5E1D9;
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 10px;
    }

    .metric-label {
        color: #777D77;
        font-size: 13px;
    }

    .metric-value {
        color: #263632;
        font-size: 27px;
        font-weight: 750;
    }

    h1, h2, h3 {
        color: #263632;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 2. DATABASE AND FILE LOCATIONS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EDGE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "higgs_network_edges.parquet"
)

BRIDGE_USER_FILE = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "higgs_bridge_user_metrics.csv"
)

TOP_BRIDGE_FILE = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "higgs_top_bridge_users.csv"
)

COMMUNITY_LINK_FILE = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "higgs_community_links.csv"
)

ALLOWED_TABLES = {
    "higgs_interaction_summary",
    "higgs_hourly_activity",
    "higgs_hourly_by_type",
    "higgs_daily_activity",
    "higgs_retweet_velocity",
    "higgs_retweet_time_gaps",
    "higgs_user_network_metrics",
    "higgs_community_summary",
    "higgs_top_users"
}


# ============================================================
# 3. DATABASE DATA LOADING
# ============================================================

@st.cache_data(ttl=300)
def load_table(table_name):

    if table_name not in ALLOWED_TABLES:
        raise ValueError("Unknown database table")

    with psycopg.connect("dbname=echomap") as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                f"SELECT data FROM {table_name}"
            )
            rows = cursor.fetchall()

    records = [row[0] for row in rows]

    if not records:
        return pd.DataFrame()

    return pd.json_normalize(records)


@st.cache_data(ttl=300)
def load_community_members(community_id):

    with psycopg.connect("dbname=echomap") as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT data
                FROM higgs_user_network_metrics
                WHERE data->>'community_id' = %s
                ORDER BY (data->>'degree')::INTEGER DESC
                LIMIT 100
                """,
                (str(community_id),)
            )
            rows = cursor.fetchall()

    return pd.json_normalize([row[0] for row in rows])


@st.cache_data(ttl=300)
def search_user(user_id):

    with psycopg.connect("dbname=echomap") as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT data
                FROM higgs_user_network_metrics
                WHERE data->>'user_id' = %s
                LIMIT 1
                """,
                (str(user_id),)
            )
            row = cursor.fetchone()

    if row is None:
        return pd.DataFrame()

    return pd.json_normalize([row[0]])


@st.cache_data(ttl=300)
def search_community_user(community_id, user_id):

    with psycopg.connect("dbname=echomap") as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT data
                FROM higgs_user_network_metrics
                WHERE data->>'community_id' = %s
                AND data->>'user_id' = %s
                LIMIT 1
                """,
                (str(community_id), str(user_id))
            )
            row = cursor.fetchone()

    if row is None:
        return pd.DataFrame()

    return pd.json_normalize([row[0]])


@st.cache_data(ttl=300)
def load_user_metrics_for_ids(user_ids):

    if not user_ids:
        return pd.DataFrame()

    ids = [str(user_id) for user_id in user_ids]

    with psycopg.connect("dbname=echomap") as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT data
                FROM higgs_user_network_metrics
                WHERE data->>'user_id' = ANY(%s)
                """,
                (ids,)
            )
            rows = cursor.fetchall()

    if not rows:
        return pd.DataFrame()

    return pd.json_normalize([row[0] for row in rows])


# ============================================================
# 4. NETWORK EDGE LOADING
# ============================================================

@st.cache_data(ttl=300)
def load_network_edges():

    if not EDGE_FILE.exists():
        raise FileNotFoundError(
            f"Network edge file not found: {EDGE_FILE}"
        )

    edges = pd.read_parquet(EDGE_FILE)

    required_columns = [
        "source_user",
        "target_user",
        "interaction_count",
        "retweets",
        "mentions",
        "replies"
    ]

    missing = [
        column
        for column in required_columns
        if column not in edges.columns
    ]

    if missing:
        raise ValueError(
            f"Network edge file is missing columns: {missing}"
        )

    edges["source_user"] = edges["source_user"].astype(str)
    edges["target_user"] = edges["target_user"].astype(str)

    return edges


# ============================================================
# 5. BRIDGE ANALYSIS DATA LOADING
# ============================================================

@st.cache_data(ttl=300)
def load_bridge_data():

    required_files = [
        BRIDGE_USER_FILE,
        TOP_BRIDGE_FILE,
        COMMUNITY_LINK_FILE
    ]

    for file_path in required_files:

        if not file_path.exists():

            raise FileNotFoundError(
                f"Bridge analysis file not found: {file_path}. "
                "Run src/analysis/higgs_bridge_analysis.py first."
            )

    bridge_users = pd.read_csv(BRIDGE_USER_FILE)
    top_bridge_users = pd.read_csv(TOP_BRIDGE_FILE)
    community_links = pd.read_csv(COMMUNITY_LINK_FILE)

    # Correct IDs that may have been read as floating-point values.
    for dataframe in [bridge_users, top_bridge_users]:

        dataframe["user_id"] = (
            dataframe["user_id"]
            .astype(str)
            .str.replace(r"\.0$", "", regex=True)
        )

        dataframe["community_id"] = (
            dataframe["community_id"]
            .astype(str)
            .str.replace(r"\.0$", "", regex=True)
        )

    for column in ["community_a", "community_b"]:

        community_links[column] = (
            community_links[column]
            .astype(str)
            .str.replace(r"\.0$", "", regex=True)
        )

    return bridge_users, top_bridge_users, community_links


# ============================================================
# 6. FIND A USER'S CONNECTIONS
# ============================================================

def get_user_connections(user_id, edges):

    user_id = str(user_id)

    connections = edges[
        (edges["source_user"] == user_id)
        | (edges["target_user"] == user_id)
    ].copy()

    if connections.empty:
        return pd.DataFrame()

    connections["connected_user"] = (
        connections["target_user"].where(
            connections["source_user"] == user_id,
            connections["source_user"]
        )
    )

    connections = connections.sort_values(
        "interaction_count",
        ascending=False
    ).reset_index(drop=True)

    return connections


# ============================================================
# 7. COMMUNITY INFORMATION FOR CONNECTIONS
# ============================================================

def add_connection_communities(connections, selected_community):

    if connections.empty:
        return connections

    connected_ids = tuple(
        connections["connected_user"].astype(str).unique()
    )

    user_metrics = load_user_metrics_for_ids(connected_ids)

    if user_metrics.empty:

        connections["connected_community"] = "Unknown"
        connections["community_type"] = "Unknown"

        return connections

    user_metrics = user_metrics[
        ["user_id", "community_id"]
    ].copy()

    user_metrics["user_id"] = (
        user_metrics["user_id"].astype(str)
    )

    user_metrics["community_id"] = (
        user_metrics["community_id"].astype(str)
    )

    connections = connections.merge(
        user_metrics,
        left_on="connected_user",
        right_on="user_id",
        how="left"
    )

    connections = connections.rename(
        columns={
            "community_id": "connected_community"
        }
    )

    connections["connected_community"] = (
        connections["connected_community"].fillna("Unknown")
    )

    connections["community_type"] = (
        connections["connected_community"].apply(
            lambda community:
                "Same community"
                if community == str(selected_community)
                else (
                    "Other community"
                    if community != "Unknown"
                    else "Unknown"
                )
        )
    )

    return connections


# ============================================================
# 8. COMMUNITY GRAPH CREATION
# ============================================================

def create_community_graph(members, edges):

    graph = nx.Graph()

    for _, member in members.iterrows():

        user_id = str(member["user_id"])

        graph.add_node(
            user_id,
            degree=int(member["degree"]),
            weighted_degree=int(member["weighted_degree"]),
            community_id=int(float(member["community_id"]))
        )

    selected_ids = set(graph.nodes())

    community_edges = edges[
        edges["source_user"].isin(selected_ids)
        & edges["target_user"].isin(selected_ids)
    ]

    for _, edge in community_edges.iterrows():

        graph.add_edge(
            str(edge["source_user"]),
            str(edge["target_user"]),
            weight=int(edge["interaction_count"]),
            retweets=int(edge["retweets"]),
            mentions=int(edge["mentions"]),
            replies=int(edge["replies"])
        )

    return graph, community_edges


# ============================================================
# 9. DRAW COMMUNITY GRAPH
# ============================================================

def draw_community_graph(graph):

    if graph.number_of_nodes() == 0:
        st.info("There are no users available to visualise.")
        return

    positions = nx.spring_layout(
        graph,
        seed=42,
        iterations=50,
        weight="weight"
    )

    edge_x = []
    edge_y = []

    for source, target in graph.edges():

        x0, y0 = positions[source]
        x1, y1 = positions[target]

        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(
                width=0.7,
                color="rgba(120,130,125,0.35)"
            ),
            hoverinfo="none",
            name="User connections"
        )
    )

    node_x = []
    node_y = []
    node_degrees = []
    node_sizes = []
    node_hover = []

    for node, attributes in graph.nodes(data=True):

        x, y = positions[node]

        degree = attributes["degree"]
        weighted_degree = attributes["weighted_degree"]

        node_x.append(x)
        node_y.append(y)
        node_degrees.append(degree)

        node_sizes.append(
            max(9, min(30, 8 + degree ** 0.5))
        )

        node_hover.append(
            f"User ID: {node}"
            f"<br>Degree: {degree:,}"
            f"<br>Weighted degree: {weighted_degree:,}"
        )

    figure.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers",
            name="Users",
            text=node_hover,
            hovertemplate="%{text}<extra></extra>",
            marker=dict(
                size=node_sizes,
                color=node_degrees,
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="Degree"),
                line=dict(width=1, color="#FFFFFF"),
                opacity=0.9
            )
        )
    )

    figure.update_layout(
        title="Community User Connection Network",
        showlegend=False,
        height=650,
        plot_bgcolor="#F5F3EF",
        paper_bgcolor="#F5F3EF",
        margin=dict(l=10, r=10, t=55, b=10),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False
        ),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False
        )
    )

    st.plotly_chart(
        figure,
        use_container_width=True
    )


# ============================================================
# 10. DRAW INDIVIDUAL USER CONNECTION GRAPH
# ============================================================

def draw_user_connection_graph(user_id, connections, user_profile):

    if connections.empty:
        st.info("No observed connections are available for this user.")
        return

    user_id = str(user_id)

    displayed_connections = connections.head(25).copy()

    graph = nx.Graph()

    central_degree = int(user_profile["degree"])
    central_weighted_degree = int(
        user_profile["weighted_degree"]
    )

    graph.add_node(
        user_id,
        degree=central_degree,
        weighted_degree=central_weighted_degree,
        node_type="Selected user"
    )

    for _, connection in displayed_connections.iterrows():

        connected_user = str(connection["connected_user"])

        graph.add_node(
            connected_user,
            degree=0,
            weighted_degree=0,
            node_type="Connected user"
        )

        graph.add_edge(
            user_id,
            connected_user,
            weight=int(connection["interaction_count"]),
            retweets=int(connection["retweets"]),
            mentions=int(connection["mentions"]),
            replies=int(connection["replies"])
        )

    positions = nx.spring_layout(
        graph,
        seed=42,
        k=0.8,
        iterations=80
    )

    edge_x = []
    edge_y = []

    for source, target in graph.edges():

        x0, y0 = positions[source]
        x1, y1 = positions[target]

        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(
                width=1.2,
                color="rgba(100,110,105,0.45)"
            ),
            hoverinfo="none",
            name="Connections"
        )
    )

    node_x = []
    node_y = []
    node_text = []
    node_sizes = []
    node_colors = []

    for node, attributes in graph.nodes(data=True):

        x, y = positions[node]

        node_x.append(x)
        node_y.append(y)

        if node == user_id:

            node_text.append(
                f"Selected User: {node}"
                f"<br>Degree: {central_degree:,}"
                f"<br>Weighted degree: {central_weighted_degree:,}"
            )

            node_sizes.append(36)
            node_colors.append("#D19A45")

        else:

            connection = displayed_connections[
                displayed_connections["connected_user"].astype(str)
                == node
            ].iloc[0]

            community = connection.get(
                "connected_community",
                "Unknown"
            )

            node_text.append(
                f"Connected User: {node}"
                f"<br>Interactions: {int(connection['interaction_count']):,}"
                f"<br>Community: {community}"
            )

            node_sizes.append(17)
            node_colors.append("#46766A")

    figure.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=[user_id] + [
                str(x)
                for x in displayed_connections["connected_user"]
            ],
            textposition="top center",
            textfont=dict(size=9),
            hovertext=node_text,
            hovertemplate="%{hovertext}<extra></extra>",
            marker=dict(
                size=node_sizes,
                color=node_colors,
                line=dict(width=1, color="white")
            ),
            name="Users"
        )
    )

    figure.update_layout(
        title=f"Connection Network Around User {user_id}",
        height=650,
        showlegend=False,
        plot_bgcolor="#F5F3EF",
        paper_bgcolor="#F5F3EF",
        margin=dict(l=10, r=10, t=55, b=10),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False
        ),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False
        )
    )

    st.plotly_chart(
        figure,
        use_container_width=True
    )

    st.caption(
        "The highlighted central node is the selected user. "
        "The surrounding nodes represent their 25 strongest "
        "observed connections. Lines represent undirected "
        "interaction relationships."
    )


# ============================================================
# 11. USER CONNECTION EXPLORER
# ============================================================

def show_user_explorer(user_id, selected_community, network_edges):

    user_result = search_community_user(
        selected_community,
        user_id
    )

    if user_result.empty:

        st.warning(
            f"User {user_id} was not found in Community "
            f"{selected_community}."
        )
        return

    user_profile = user_result.iloc[0]

    st.success(
        f"User {user_id} belongs to Community {selected_community}."
    )

    st.subheader("User Network Profile")

    profile_col1, profile_col2, profile_col3, profile_col4 = (
        st.columns(4)
    )

    profile_col1.metric(
        "User ID",
        str(int(float(user_profile["user_id"])))
    )

    profile_col2.metric(
        "Degree",
        f"{int(user_profile['degree']):,}"
    )

    profile_col3.metric(
        "Weighted degree",
        f"{int(user_profile['weighted_degree']):,}"
    )

    profile_col4.metric(
        "Community",
        str(int(float(user_profile["community_id"])))
    )

    metric_col1, metric_col2 = st.columns(2)

    metric_col1.metric(
        "Degree centrality",
        f"{float(user_profile['degree_centrality']):.8f}"
    )

    metric_col2.metric(
        "Approx. betweenness centrality",
        f"{float(user_profile['betweenness_centrality_approx']):.8f}"
    )

    st.divider()

    connections = get_user_connections(
        user_id,
        network_edges
    )

    if connections.empty:

        st.warning(
            "No network connections were found for this user."
        )
        return

    connections = add_connection_communities(
        connections,
        selected_community
    )

    total_connections = len(connections)

    same_community = int(
        (connections["community_type"] == "Same community").sum()
    )

    other_community = int(
        (connections["community_type"] == "Other community").sum()
    )

    unknown_community = int(
        (connections["community_type"] == "Unknown").sum()
    )

    st.subheader("Connection Overview")

    connection_col1, connection_col2, connection_col3 = (
        st.columns(3)
    )

    connection_col1.metric(
        "Total observed connections",
        f"{total_connections:,}"
    )

    connection_col2.metric(
        "Same community",
        f"{same_community:,}"
    )

    connection_col3.metric(
        "Other communities",
        f"{other_community:,}"
    )

    if unknown_community > 0:

        st.caption(
            f"{unknown_community:,} connections have no matching "
            "community record in the user metrics table."
        )

    st.subheader("Connections Within and Beyond the Community")

    community_distribution = pd.DataFrame({
        "Connection group": [
            "Same community",
            "Other communities",
            "Unknown"
        ],
        "Number of connections": [
            same_community,
            other_community,
            unknown_community
        ]
    })

    community_distribution = community_distribution[
        community_distribution["Number of connections"] > 0
    ]

    if not community_distribution.empty:

        figure = px.pie(
            community_distribution,
            names="Connection group",
            values="Number of connections",
            hole=0.45,
            title="Distribution of the user's connections"
        )

        st.plotly_chart(
            figure,
            use_container_width=True
        )

    st.divider()

    st.subheader("Top 10 Connected Users")

    top_connections = connections.head(10).copy()

    display_columns = [
        "connected_user",
        "interaction_count",
        "retweets",
        "mentions",
        "replies",
        "connected_community",
        "community_type"
    ]

    st.dataframe(
        top_connections[display_columns],
        use_container_width=True,
        hide_index=True,
        column_config={
            "connected_user": st.column_config.TextColumn(
                "Connected user"
            ),
            "interaction_count": st.column_config.NumberColumn(
                "Interactions",
                format="%d"
            ),
            "retweets": st.column_config.NumberColumn(
                "Retweets",
                format="%d"
            ),
            "mentions": st.column_config.NumberColumn(
                "Mentions",
                format="%d"
            ),
            "replies": st.column_config.NumberColumn(
                "Replies",
                format="%d"
            ),
            "connected_community": st.column_config.TextColumn(
                "Community ID"
            ),
            "community_type": st.column_config.TextColumn(
                "Community relationship"
            )
        }
    )

    st.divider()

    with st.expander("View all observed connections"):

        st.dataframe(
            connections[display_columns],
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    st.subheader("Interactive User Connection Network")

    st.write(
        "This network focuses on the selected user and their "
        "25 strongest observed connections."
    )

    draw_user_connection_graph(
        user_id,
        connections,
        user_profile
    )

    st.caption(
        "Network relationships are undirected in this analysis. "
        "They show observed interactions, not proven information "
        "transmission or causation."
    )


# ============================================================
# 12. LOAD DASHBOARD DATA
# ============================================================

try:

    interaction_summary = load_table(
        "higgs_interaction_summary"
    )

    hourly_activity = load_table(
        "higgs_hourly_activity"
    )

    hourly_by_type = load_table(
        "higgs_hourly_by_type"
    )

    daily_activity = load_table(
        "higgs_daily_activity"
    )

    retweet_velocity = load_table(
        "higgs_retweet_velocity"
    )

    community_summary = load_table(
        "higgs_community_summary"
    )

    top_users = load_table(
        "higgs_top_users"
    )

    network_edges = load_network_edges()

    bridge_users, top_bridge_users, community_links = (
        load_bridge_data()
    )

except Exception as error:

    st.error("Could not load EchoMap data.")
    st.exception(error)
    st.stop()


# ============================================================
# 13. PREPARE DATA
# ============================================================

if not daily_activity.empty:

    daily_activity["date"] = pd.to_datetime(
        daily_activity["date"],
        errors="coerce"
    )

if not hourly_by_type.empty:

    hourly_by_type["hour"] = pd.to_datetime(
        hourly_by_type["hour"],
        errors="coerce",
        utc=True
    )

if not hourly_activity.empty:

    hourly_activity["hour"] = pd.to_datetime(
        hourly_activity["hour"],
        errors="coerce",
        utc=True
    )

if not retweet_velocity.empty:

    retweet_velocity["hour"] = pd.to_datetime(
        retweet_velocity["hour"],
        errors="coerce",
        utc=True
    )

interaction_types = ["RT", "MT", "RE"]

interaction_names = {
    "RT": "Retweets",
    "MT": "Mentions",
    "RE": "Replies"
}

for column in interaction_types:

    if column not in daily_activity.columns:
        daily_activity[column] = 0

    if column not in hourly_by_type.columns:
        hourly_by_type[column] = 0


# ============================================================
# 14. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown(
    "<h1 style='color:#D8B477;'>◈ EchoMap</h1>",
    unsafe_allow_html=True
)

st.sidebar.markdown(
    "<p style='color:#F5F3EF;font-size:12px;'>"
    "INFORMATION DIFFUSION INTELLIGENCE PLATFORM</p>",
    unsafe_allow_html=True
)

st.sidebar.divider()

st.sidebar.markdown("### ACTIVE DATASET")
st.sidebar.markdown("**Higgs Twitter Dataset**")

st.sidebar.divider()

st.sidebar.markdown("### PLATFORM MODULES")

page = st.sidebar.radio(
    "Choose a module",
    [
        "Interaction Analysis",
        "Temporal Analysis",
        "Community Detection",
        "Network Influence",
        "Community Bridge Analysis"
    ],
    index=0
)

st.sidebar.divider()

st.sidebar.markdown("### INTERACTIVE FILTERS")

if not daily_activity.empty:

    min_date = daily_activity["date"].min().date()
    max_date = daily_activity["date"].max().date()

    selected_dates = st.sidebar.date_input(
        "Select date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:

        start_date, end_date = selected_dates

    elif isinstance(selected_dates, tuple) and len(selected_dates) == 1:

        start_date = selected_dates[0]
        end_date = selected_dates[0]

    else:

        start_date = min_date
        end_date = max_date

else:

    start_date = None
    end_date = None


selected_types = st.sidebar.multiselect(
    "Select interaction types",
    options=interaction_types,
    default=interaction_types,
    format_func=lambda x: f"{x} - {interaction_names[x]}"
)

st.sidebar.divider()

st.sidebar.caption(
    "EchoMap analyses interaction patterns and network structure. "
    "It does not perform sentiment analysis or prove causation."
)


# ============================================================
# 15. APPLY DATE AND INTERACTION FILTERS
# ============================================================

filtered_daily = daily_activity.copy()

if start_date is not None and end_date is not None:

    filtered_daily = filtered_daily[
        (filtered_daily["date"].dt.date >= start_date)
        & (filtered_daily["date"].dt.date <= end_date)
    ]

for column in interaction_types:

    if column not in selected_types:
        filtered_daily[column] = 0

filtered_daily["total_interactions_filtered"] = (
    filtered_daily[interaction_types].sum(axis=1)
)

filtered_total = int(
    filtered_daily["total_interactions_filtered"].sum()
)

filtered_retweets = int(filtered_daily["RT"].sum())
filtered_mentions = int(filtered_daily["MT"].sum())
filtered_replies = int(filtered_daily["RE"].sum())

filtered_hourly = hourly_by_type.copy()

if start_date is not None and end_date is not None:

    filtered_hourly = filtered_hourly[
        (filtered_hourly["hour"].dt.date >= start_date)
        & (filtered_hourly["hour"].dt.date <= end_date)
    ]

for column in interaction_types:

    if column not in selected_types:
        filtered_hourly[column] = 0

filtered_hourly_long = filtered_hourly.melt(
    id_vars=["hour"],
    value_vars=interaction_types,
    var_name="interaction",
    value_name="interaction_count"
)

filtered_hourly_long = filtered_hourly_long[
    filtered_hourly_long["interaction"].isin(selected_types)
]


# ============================================================
# 16. COMMON PAGE HEADER
# ============================================================

st.markdown(
    "<p class='main-title'>EchoMap</p>",
    unsafe_allow_html=True
)

st.markdown(
    "<p class='subtitle'>"
    "Information Diffusion Intelligence Platform | "
    "Higgs Twitter Dataset"
    "</p>",
    unsafe_allow_html=True
)


# ============================================================
# 17. REUSABLE METRIC CARD
# ============================================================

def show_metric(label, value):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value:,}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 18. MODULE 1 - INTERACTION ANALYSIS
# ============================================================

if page == "Interaction Analysis":

    st.header("◈ Interaction Analysis")

    st.write(
        "Explore the different ways users interact through "
        "retweets, mentions and replies."
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        show_metric("Total interactions", filtered_total)

    with col2:
        show_metric("Retweets", filtered_retweets)

    with col3:
        show_metric("Mentions", filtered_mentions)

    with col4:
        show_metric("Replies", filtered_replies)

    st.divider()

    st.subheader("Interaction Type Distribution")

    distribution = pd.DataFrame({
        "Interaction": [
            "Retweets",
            "Mentions",
            "Replies"
        ],
        "Count": [
            filtered_retweets,
            filtered_mentions,
            filtered_replies
        ]
    })

    distribution = distribution[
        distribution["Interaction"].isin(
            [
                interaction_names[x]
                for x in selected_types
            ]
        )
    ]

    if not distribution.empty:

        fig = px.pie(
            distribution,
            names="Interaction",
            values="Count",
            hole=0.45,
            title="Distribution of selected interactions"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info("Select at least one interaction type.")

    st.subheader("Interaction Summary")

    st.dataframe(
        distribution,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 19. MODULE 2 - TEMPORAL ANALYSIS
# ============================================================

elif page == "Temporal Analysis":

    st.header("◈ Temporal Analysis")

    st.write(
        "Study how interactions change over time and identify "
        "periods of high and low activity."
    )

    col1, col2 = st.columns(2)

    with col1:
        show_metric(
            "Interactions in selected period",
            filtered_total
        )

    with col2:
        show_metric(
            "Retweets in selected period",
            filtered_retweets
        )

    st.divider()

    st.subheader("Hourly Interaction Activity")

    if not filtered_hourly_long.empty:

        fig = px.line(
            filtered_hourly_long,
            x="hour",
            y="interaction_count",
            color="interaction",
            markers=False,
            title="Hourly activity by interaction type",
            labels={
                "hour": "Time (UTC)",
                "interaction_count": "Number of interactions",
                "interaction": "Interaction type"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info(
            "No hourly activity for the selected filters."
        )

    st.subheader("Daily Interaction Activity")

    if not filtered_daily.empty:

        daily_long = filtered_daily.melt(
            id_vars=["date"],
            value_vars=interaction_types,
            var_name="interaction",
            value_name="interaction_count"
        )

        daily_long = daily_long[
            daily_long["interaction"].isin(selected_types)
        ]

        fig = px.bar(
            daily_long,
            x="date",
            y="interaction_count",
            color="interaction",
            barmode="stack",
            title="Daily interaction volume",
            labels={
                "date": "Date",
                "interaction_count": "Interactions",
                "interaction": "Interaction type"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Retweet Velocity")

    velocity = retweet_velocity.copy()

    if start_date is not None and end_date is not None:

        velocity = velocity[
            (velocity["hour"].dt.date >= start_date)
            & (velocity["hour"].dt.date <= end_date)
        ]

    if "RT" in selected_types and not velocity.empty:

        fig = px.line(
            velocity,
            x="hour",
            y="retweets_per_hour",
            title="Retweets per hour",
            labels={
                "hour": "Time (UTC)",
                "retweets_per_hour": "Retweets per hour"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info(
            "Select RT to view retweet velocity."
        )


# ============================================================
# 20. MODULE 3 - COMMUNITY DETECTION
# ============================================================

elif page == "Community Detection":

    st.header("◈ Community Detection")

    st.write(
        "Explore groups of users identified through their "
        "observed interaction relationships."
    )

    st.info(
        "Communities were identified using the Louvain algorithm "
        "on the undirected Higgs interaction network."
    )

    if not community_summary.empty:

        community_count = len(community_summary)

        largest_community = int(
            community_summary["user_count"].max()
        )

        col1, col2 = st.columns(2)

        with col1:
            show_metric(
                "Detected communities",
                community_count
            )

        with col2:
            show_metric(
                "Largest community size",
                largest_community
            )

        st.divider()

        st.subheader("Largest Communities")

        largest = community_summary.sort_values(
            "user_count",
            ascending=False
        ).head(20)

        fig = px.bar(
            largest,
            x="community_id",
            y="user_count",
            title="20 largest communities",
            labels={
                "community_id": "Community ID",
                "user_count": "Number of users"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.divider()

        st.subheader("Explore a Community")

        community_ids = sorted(
            community_summary["community_id"]
            .dropna()
            .tolist()
        )

        largest_row = community_summary.loc[
            community_summary["user_count"].idxmax()
        ]

        largest_id = largest_row["community_id"]

        default_index = community_ids.index(largest_id)

        selected_community = st.selectbox(
            "Choose a community",
            community_ids,
            index=default_index
        )

        selected_summary = community_summary[
            community_summary["community_id"].astype(str)
            == str(selected_community)
        ]

        members = load_community_members(
            selected_community
        )

        st.subheader("Community Profile")

        if not selected_summary.empty:

            profile = selected_summary.iloc[0]

            stat1, stat2, stat3, stat4 = st.columns(4)

            stat1.metric(
                "Total members",
                f"{int(profile['user_count']):,}"
            )

            stat2.metric(
                "Average degree",
                f"{float(profile['average_degree']):,.2f}"
            )

            stat3.metric(
                "Average degree centrality",
                f"{float(profile['average_degree_centrality']):.5f}"
            )

            stat4.metric(
                "Weighted interactions",
                f"{int(profile['total_weighted_interactions']):,}"
            )

        st.divider()

        st.subheader("Search Within This Community")

        st.write(
            "Search for a member to automatically explore their "
            "network profile, connected users and community relationships."
        )

        with st.form("community_user_search_form"):

            community_search = st.text_input(
                "Enter a user ID",
                value="19913" if str(selected_community) == "63" else "",
                placeholder="For example: 19913"
            )

            search_submitted = st.form_submit_button(
                "Search and Analyse User",
                use_container_width=True
            )

        if search_submitted:

            if community_search.strip():

                if not community_search.strip().isdigit():

                    st.error(
                        "Please enter a numeric Higgs user ID."
                    )

                else:

                    show_user_explorer(
                        community_search.strip(),
                        selected_community,
                        network_edges
                    )

            else:

                st.warning("Please enter a user ID.")

        st.divider()

        st.subheader("Most Connected Community Members")

        if not members.empty:

            st.write(
                "These are the 100 highest-degree members "
                "returned for this community."
            )

            st.dataframe(
                members,
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            st.subheader("Interactive Community Network")

            st.write(
                "Explore the connections between selected "
                "high-degree members. Larger nodes represent "
                "users with more direct connections."
            )

            member_limit = st.slider(
                "Number of members to display",
                min_value=20,
                max_value=100,
                value=60,
                step=10
            )

            graph_members = members.head(
                member_limit
            ).copy()

            graph, graph_edges = create_community_graph(
                graph_members,
                network_edges
            )

            graph_col1, graph_col2, graph_col3 = st.columns(3)

            graph_col1.metric(
                "Users displayed",
                f"{graph.number_of_nodes():,}"
            )

            graph_col2.metric(
                "Connections displayed",
                f"{graph.number_of_edges():,}"
            )

            graph_col3.metric(
                "Interactions on displayed connections",
                f"{int(graph_edges['interaction_count'].sum()):,}"
            )

            if graph.number_of_edges() > 0:

                draw_community_graph(graph)

            else:

                st.warning(
                    "No connections were found among this selected "
                    "subset of members. Try increasing the member limit."
                )

            st.caption(
                "This graph shows only the selected high-degree members "
                "and connections between them. It is not the complete "
                "community network."
            )

        else:

            st.info(
                "No members found for this community."
            )

    else:

        st.warning(
            "Community data is not available."
        )


# ============================================================
# 21. MODULE 4 - NETWORK INFLUENCE
# ============================================================

elif page == "Network Influence":

    st.header("◈ Network Influence")

    st.write(
        "Explore users who occupy important structural positions "
        "in the observed interaction network."
    )

    st.info(
        "Degree measures direct connections. Betweenness centrality "
        "is an approximation calculated using sampled nodes."
    )

    st.subheader("Top Users by Degree")

    if not top_users.empty:

        top_users["user_id"] = (
            top_users["user_id"]
            .apply(lambda value: str(int(float(value))))
        )

        fig = px.bar(
            top_users.head(20).sort_values(
                "degree",
                ascending=True
            ),
            x="degree",
            y="user_id",
            orientation="h",
            title="Top 20 users by degree",
            labels={
                "degree": "Number of connected users",
                "user_id": "User ID"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Top 100 Network Users")

        st.dataframe(
            top_users,
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    st.subheader("Search for a User")

    user_id_input = st.text_input(
        "Enter a Higgs user ID",
        placeholder="For example: 88"
    )

    if st.button("Search User"):

        if user_id_input.strip():

            user_result = search_user(
                user_id_input.strip()
            )

            if not user_result.empty:

                st.success("User found!")

                st.dataframe(
                    user_result,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.warning("User ID not found.")

        else:

            st.warning(
                "Please enter a user ID."
            )

    st.caption(
        "Network metrics describe structural position, not proof "
        "that a user caused information to spread."
    )


# ============================================================
# 22. MODULE 5 - COMMUNITY BRIDGE ANALYSIS
# ============================================================

elif page == "Community Bridge Analysis":

    st.header("◈ Community Bridge Analysis")

    st.write(
        "Identify users whose observed connections span multiple "
        "communities and explore relationships between communities."
    )

    st.info(
        "Bridge rankings describe structural positions in the "
        "undirected interaction network. They do not prove information "
        "transmission or causation."
    )

    # --------------------------------------------------------
    # OVERVIEW METRICS
    # --------------------------------------------------------

    total_bridge_users = len(bridge_users)

    total_community_links = len(community_links)

    total_cross_connections = int(
        bridge_users["external_connections"].sum()
    )

    total_network_users = len(bridge_users)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Potential bridge users",
        f"{total_bridge_users:,}"
    )

    col2.metric(
        "Community-to-community links",
        f"{total_community_links:,}"
    )

    col3.metric(
        "External connections",
        f"{total_cross_connections:,}"
    )

    col4.metric(
        "Users with bridge connections",
        f"{total_network_users:,}"
    )

    st.divider()

    # --------------------------------------------------------
    # BRIDGE USER FILTERS
    # --------------------------------------------------------

    st.subheader("Potential Bridge User Rankings")

    st.write(
        "Rank users by their number of connections outside "
        "their assigned community."
    )

    filter_col1, filter_col2 = st.columns(2)

    community_options = ["All communities"] + sorted(
        bridge_users["community_id"].dropna().unique().tolist(),
        key=lambda value: int(value)
    )

    with filter_col1:

        selected_bridge_community = st.selectbox(
            "Filter by user's community",
            community_options,
            key="bridge_community_filter"
        )

    with filter_col2:

        minimum_external = st.number_input(
            "Minimum external connections",
            min_value=1,
            max_value=max(
                1,
                int(bridge_users["external_connections"].max())
            ),
            value=1,
            step=1
        )

    filtered_bridges = bridge_users.copy()

    if selected_bridge_community != "All communities":

        filtered_bridges = filtered_bridges[
            filtered_bridges["community_id"]
            == selected_bridge_community
        ]

    filtered_bridges = filtered_bridges[
        filtered_bridges["external_connections"]
        >= minimum_external
    ]

    filtered_bridges = filtered_bridges.sort_values(
        [
            "external_connections",
            "external_community_count",
            "participation_coefficient"
        ],
        ascending=[False, False, False]
    )

    st.caption(
        f"{len(filtered_bridges):,} users match the selected filters."
    )

    bridge_display_columns = [
        "bridge_rank",
        "user_id",
        "community_id",
        "degree",
        "external_connections",
        "external_community_count",
        "bridge_ratio",
        "participation_coefficient"
    ]

    st.dataframe(
        filtered_bridges[bridge_display_columns].head(100),
        use_container_width=True,
        hide_index=True,
        column_config={
            "bridge_rank": st.column_config.NumberColumn(
                "Overall rank",
                format="%d"
            ),
            "user_id": st.column_config.TextColumn(
                "User ID"
            ),
            "community_id": st.column_config.TextColumn(
                "Home community"
            ),
            "degree": st.column_config.NumberColumn(
                "Total connections",
                format="%d"
            ),
            "external_connections": st.column_config.NumberColumn(
                "External connections",
                format="%d"
            ),
            "external_community_count": st.column_config.NumberColumn(
                "Other communities reached",
                format="%d"
            ),
            "bridge_ratio": st.column_config.NumberColumn(
                "Bridge ratio",
                format="%.3f"
            ),
            "participation_coefficient": st.column_config.NumberColumn(
                "Participation coefficient",
                format="%.3f"
            )
        }
    )

    st.caption(
        "Bridge ratio = external connections divided by total connections. "
        "Participation coefficient measures how evenly a user's "
        "connections are distributed across communities."
    )

    st.divider()

    # --------------------------------------------------------
    # TOP BRIDGE USERS CHART
    # --------------------------------------------------------

    st.subheader("Top 20 Potential Bridge Users")

    top_20 = filtered_bridges.head(20).copy()

    if not top_20.empty:

        top_20["user_label"] = (
            "User " + top_20["user_id"].astype(str)
        )

        fig = px.bar(
            top_20.sort_values(
                "external_connections",
                ascending=True
            ),
            x="external_connections",
            y="user_label",
            orientation="h",
            color="bridge_ratio",
            color_continuous_scale="Viridis",
            title="Users with the most cross-community connections",
            labels={
                "external_connections": "External connections",
                "user_label": "User",
                "bridge_ratio": "Bridge ratio"
            }
        )

        fig.update_layout(
            height=600,
            plot_bgcolor="#F5F3EF",
            paper_bgcolor="#F5F3EF"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.warning(
            "No bridge users match the selected filters."
        )

    st.divider()

    # --------------------------------------------------------
    # BRIDGE RATIO AND PARTICIPATION ANALYSIS
    # --------------------------------------------------------

    st.subheader("Bridge Structure Analysis")

    if not filtered_bridges.empty:

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:

            fig = px.histogram(
                filtered_bridges,
                x="bridge_ratio",
                nbins=25,
                title="Distribution of bridge ratios",
                labels={
                    "bridge_ratio": "Bridge ratio",
                    "count": "Number of users"
                }
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with chart_col2:

            scatter_data = filtered_bridges.sample(
                min(5000, len(filtered_bridges)),
                random_state=42
            )

            fig = px.scatter(
                scatter_data,
                x="external_connections",
                y="participation_coefficient",
                color="community_id",
                hover_data=[
                    "user_id",
                    "degree",
                    "external_community_count",
                    "bridge_ratio"
                ],
                title="External connections vs participation",
                labels={
                    "external_connections": "External connections",
                    "participation_coefficient": "Participation coefficient",
                    "community_id": "Home community"
                }
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    st.divider()

    # --------------------------------------------------------
    # COMMUNITY-TO-COMMUNITY CONNECTIONS
    # --------------------------------------------------------

    st.subheader("Community-to-Community Connections")

    st.write(
        "Explore which communities have the strongest observed "
        "interaction relationships with one another."
    )

    link_col1, link_col2 = st.columns(2)

    with link_col1:

        number_of_links = st.slider(
            "Number of community links to display",
            min_value=10,
            max_value=min(100, len(community_links)),
            value=min(30, len(community_links)),
            step=10
        )

    with link_col2:

        link_measure = st.selectbox(
            "Rank links by",
            [
                "total_interactions",
                "connecting_user_pairs"
            ],
            format_func=lambda value: (
                "Total observed interactions"
                if value == "total_interactions"
                else "Connecting user pairs"
            )
        )

    ranked_links = community_links.sort_values(
        link_measure,
        ascending=False
    ).head(number_of_links).copy()

    st.dataframe(
        ranked_links[
            [
                "link_rank",
                "community_a",
                "community_b",
                "connecting_user_pairs",
                "total_interactions"
            ]
        ],
        use_container_width=True,
        hide_index=True,
        column_config={
            "link_rank": st.column_config.NumberColumn(
                "Rank",
                format="%d"
            ),
            "community_a": st.column_config.TextColumn(
                "Community A"
            ),
            "community_b": st.column_config.TextColumn(
                "Community B"
            ),
            "connecting_user_pairs": st.column_config.NumberColumn(
                "Connecting user pairs",
                format="%d"
            ),
            "total_interactions": st.column_config.NumberColumn(
                "Observed interactions",
                format="%d"
            )
        }
    )

    st.divider()

    # --------------------------------------------------------
    # INTERACTIVE COMMUNITY NETWORK GRAPH
    # --------------------------------------------------------

    st.subheader("Interactive Community Network")

    st.write(
        "Each node represents a detected community. Each line "
        "represents observed interaction connections between "
        "two different communities."
    )

    if not ranked_links.empty:

        graph = nx.Graph()

        for _, link in ranked_links.iterrows():

            community_a = str(link["community_a"])
            community_b = str(link["community_b"])

            graph.add_edge(
                community_a,
                community_b,
                interactions=int(link["total_interactions"]),
                user_pairs=int(link["connecting_user_pairs"])
            )

        positions = nx.spring_layout(
            graph,
            seed=42,
            k=0.8,
            iterations=80,
            weight="interactions"
        )

        edge_x = []
        edge_y = []

        for source, target in graph.edges():

            x0, y0 = positions[source]
            x1, y1 = positions[target]

            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

        figure = go.Figure()

        figure.add_trace(
            go.Scatter(
                x=edge_x,
                y=edge_y,
                mode="lines",
                line=dict(
                    width=1.2,
                    color="rgba(100,110,105,0.45)"
                ),
                hoverinfo="none",
                name="Community connections"
            )
        )

        node_x = []
        node_y = []
        node_text = []
        node_size = []
        node_hover = []

        for community in graph.nodes():

            x, y = positions[community]

            node_x.append(x)
            node_y.append(y)

            connections_count = graph.degree(community)

            node_size.append(
                max(15, min(45, 12 + connections_count * 2))
            )

            node_text.append(
                f"Community {community}"
            )

            node_hover.append(
                f"Community: {community}"
                f"<br>Connected communities: {connections_count}"
            )

        figure.add_trace(
            go.Scatter(
                x=node_x,
                y=node_y,
                mode="markers+text",
                text=node_text,
                textposition="top center",
                hovertext=node_hover,
                hovertemplate="%{hovertext}<extra></extra>",
                marker=dict(
                    size=node_size,
                    color=node_size,
                    colorscale="Viridis",
                    showscale=True,
                    colorbar=dict(
                        title="Connected<br>communities"
                    ),
                    line=dict(
                        width=1,
                        color="white"
                    )
                ),
                name="Communities"
            )
        )

        figure.update_layout(
            title="Community-to-Community Network",
            height=700,
            showlegend=False,
            plot_bgcolor="#F5F3EF",
            paper_bgcolor="#F5F3EF",
            margin=dict(l=10, r=10, t=55, b=10),
            xaxis=dict(
                showgrid=False,
                zeroline=False,
                showticklabels=False
            ),
            yaxis=dict(
                showgrid=False,
                zeroline=False,
                showticklabels=False
            )
        )

        st.plotly_chart(
            figure,
            use_container_width=True
        )

        st.caption(
            "The graph displays only the selected strongest community "
            "links, not all 2,644 links. Node size reflects the number "
            "of displayed neighboring communities."
        )

    else:

        st.warning(
            "No community-to-community connections are available."
        )

    st.divider()

    # --------------------------------------------------------
    # COMMUNITY PAIR EXPLORER
    # --------------------------------------------------------

    st.subheader("Explore a Community Pair")

    all_communities = sorted(
        set(community_links["community_a"].astype(str))
        | set(community_links["community_b"].astype(str)),
        key=lambda value: int(value)
    )

    if len(all_communities) >= 2:

        pair_col1, pair_col2 = st.columns(2)

        with pair_col1:

            selected_pair_a = st.selectbox(
                "Select first community",
                all_communities,
                key="bridge_pair_a"
            )

        with pair_col2:

            selected_pair_b = st.selectbox(
                "Select second community",
                all_communities,
                index=1,
                key="bridge_pair_b"
            )

        if selected_pair_a == selected_pair_b:

            st.warning(
                "Choose two different communities to inspect their link."
            )

        else:

            pair_match = community_links[
                (
                    (community_links["community_a"] == selected_pair_a)
                    & (community_links["community_b"] == selected_pair_b)
                )
                |
                (
                    (community_links["community_a"] == selected_pair_b)
                    & (community_links["community_b"] == selected_pair_a)
                )
            ]

            if not pair_match.empty:

                pair = pair_match.iloc[0]

                detail_col1, detail_col2 = st.columns(2)

                detail_col1.metric(
                    "Connecting user pairs",
                    f"{int(pair['connecting_user_pairs']):,}"
                )

                detail_col2.metric(
                    "Observed interactions",
                    f"{int(pair['total_interactions']):,}"
                )

            else:

                st.info(
                    "No observed cross-community connection was found "
                    "between this pair in the analysed network."
                )

    else:

        st.info(
            "Not enough communities are available to compare pairs."
        )

    st.caption(
        "EchoMap Community Bridge Analysis | "
        "Metrics are based on observed undirected Higgs interactions."
    )


# ============================================================
# 23. FOOTER
# ============================================================

st.divider()

st.caption(
    "EchoMap | Higgs Twitter Dataset | "
    "Research prototype for information diffusion analysis"
)
