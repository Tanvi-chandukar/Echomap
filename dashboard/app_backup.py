
import streamlit as st
import pandas as pd
import psycopg
import plotly.express as px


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
# 2. DATABASE CONNECTION AND DATA LOADING
# ============================================================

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


# ============================================================
# 3. LOAD DATA
# ============================================================

try:
    interaction_summary = load_table("higgs_interaction_summary")
    hourly_activity = load_table("higgs_hourly_activity")
    hourly_by_type = load_table("higgs_hourly_by_type")
    daily_activity = load_table("higgs_daily_activity")
    retweet_velocity = load_table("higgs_retweet_velocity")
    community_summary = load_table("higgs_community_summary")
    top_users = load_table("higgs_top_users")

except Exception as error:
    st.error("Could not connect to the EchoMap database.")
    st.exception(error)
    st.stop()


# ============================================================
# 4. PREPARE DATA
# ============================================================

if not daily_activity.empty:
    daily_activity["date"] = pd.to_datetime(
        daily_activity["date"], errors="coerce"
    )

if not hourly_by_type.empty:
    hourly_by_type["hour"] = pd.to_datetime(
        hourly_by_type["hour"], errors="coerce", utc=True
    )

if not hourly_activity.empty:
    hourly_activity["hour"] = pd.to_datetime(
        hourly_activity["hour"], errors="coerce", utc=True
    )

if not retweet_velocity.empty:
    retweet_velocity["hour"] = pd.to_datetime(
        retweet_velocity["hour"], errors="coerce", utc=True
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
# 5. SIDEBAR NAVIGATION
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
        "Network Influence"
    ],
    index=0
)

st.sidebar.divider()

st.sidebar.markdown("### INTERACTIVE FILTERS")

# Date filter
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

# Interaction type filter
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
# 6. APPLY FILTERS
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
# 7. COMMON PAGE HEADER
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
# 8. REUSABLE METRIC CARD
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
# 9. MODULE 1 - INTERACTION ANALYSIS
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
        "Interaction": ["Retweets", "Mentions", "Replies"],
        "Count": [
            filtered_retweets,
            filtered_mentions,
            filtered_replies
        ]
    })

    distribution = distribution[
        distribution["Interaction"].isin(
            [interaction_names[x] for x in selected_types]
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
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Select at least one interaction type.")

    st.subheader("Interaction Summary")

    st.dataframe(
        distribution,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 10. MODULE 2 - TEMPORAL ANALYSIS
# ============================================================

elif page == "Temporal Analysis":

    st.header("◈ Temporal Analysis")

    st.write(
        "Study how interactions change over time and identify "
        "periods of high and low activity."
    )

    col1, col2 = st.columns(2)

    with col1:
        show_metric("Interactions in selected period", filtered_total)

    with col2:
        show_metric("Retweets in selected period", filtered_retweets)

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

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("No hourly activity for the selected filters.")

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

        st.plotly_chart(fig, use_container_width=True)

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

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("Select RT to view retweet velocity.")


# ============================================================
# 11. MODULE 3 - COMMUNITY DETECTION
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
            show_metric("Detected communities", community_count)

        with col2:
            show_metric("Largest community size", largest_community)

        st.divider()

        st.subheader("Largest Communities")

        largest = community_summary.sort_values(
            "user_count", ascending=False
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

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Explore a Community")

        community_ids = sorted(
            community_summary["community_id"].dropna().tolist()
        )

        selected_community = st.selectbox(
            "Choose a community",
            community_ids
        )

        members = load_community_members(selected_community)

        if not members.empty:

            st.write(
                f"Showing up to 100 members of community "
                f"{selected_community}, ranked by degree."
            )

            st.dataframe(
                members,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info("No members found for this community.")

    else:
        st.warning("Community data is not available.")


# ============================================================
# 12. MODULE 4 - NETWORK INFLUENCE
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

        top_users["user_id"] = top_users["user_id"].astype(str)

        fig = px.bar(
            top_users.head(20).sort_values(
                "degree", ascending=True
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

        st.plotly_chart(fig, use_container_width=True)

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

            user_result = search_user(user_id_input.strip())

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
            st.warning("Please enter a user ID.")

    st.caption(
        "Network metrics describe structural position, not proof "
        "that a user caused information to spread."
    )


# ============================================================
# 13. FOOTER
# ============================================================

st.divider()

st.caption(
    "EchoMap | Higgs Twitter Dataset | "
    "Research prototype for information diffusion analysis"
)
