
from pathlib import Path
import json

import pandas as pd
import psycopg
from psycopg.types.json import Jsonb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

DATABASE_URL = "dbname=echomap"

# Each Higgs result gets its own PostgreSQL table.
DATASETS = {
    "higgs_interaction_summary": (
        "higgs_interaction_summary.csv", "csv"
    ),
    "higgs_hourly_activity": (
        "higgs_hourly_activity.csv", "csv"
    ),
    "higgs_hourly_by_type": (
        "higgs_hourly_by_type.csv", "csv"
    ),
    "higgs_daily_activity": (
        "higgs_daily_activity.csv", "csv"
    ),
    "higgs_retweet_velocity": (
        "higgs_retweet_velocity.csv", "csv"
    ),
    "higgs_retweet_time_gaps": (
        "higgs_retweet_time_gaps.csv", "csv"
    ),
    "higgs_user_network_metrics": (
        "higgs_user_network_metrics.parquet", "parquet"
    ),
    "higgs_community_summary": (
        "higgs_community_summary.csv", "csv"
    ),
    "higgs_top_users": (
        "higgs_top_users.csv", "csv"
    ),
}


def create_tables(connection):
    print("\nCREATING HIGGS DATABASE TABLES...")

    with connection.cursor() as cursor:
        for table_name in DATASETS:
            cursor.execute(f"""
                CREATE TABLE IF NOT EXISTS {table_name} (
                    record_id BIGSERIAL PRIMARY KEY,
                    data JSONB NOT NULL,
                    loaded_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
                )
            """)

    connection.commit()
    print("All Higgs tables are ready.")


def load_dataframe(file_path, file_type):
    if file_type == "csv":
        return pd.read_csv(file_path)

    if file_type == "parquet":
        return pd.read_parquet(file_path)

    raise ValueError(f"Unsupported file type: {file_type}")


def import_dataset(connection, table_name, filename, file_type):
    file_path = DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(f"Missing file: {file_path}")

    print(f"\nIMPORTING {table_name}...")

    dataframe = load_dataframe(file_path, file_type)

    print(f"Records found: {len(dataframe):,}")

    insert_sql = f"""
        INSERT INTO {table_name} (data)
        VALUES (%s)
    """

    batch_size = 1000
    inserted = 0

    with connection.cursor() as cursor:
        # This refreshes only the dedicated Higgs table.
        cursor.execute(f"TRUNCATE TABLE {table_name} RESTART IDENTITY")

        for start in range(0, len(dataframe), batch_size):
            batch = dataframe.iloc[start:start + batch_size]

            # Convert Pandas values into standard JSON-compatible values.
            records = json.loads(batch.to_json(orient="records"))

            cursor.executemany(
                insert_sql,
                [(Jsonb(record),) for record in records]
            )

            inserted += len(records)

            if inserted % 50000 == 0 or inserted == len(dataframe):
                print(f"Inserted: {inserted:,}")

    connection.commit()

    print(f"Completed: {table_name} ({inserted:,} records)")


def main():
    print("STARTING HIGGS POSTGRESQL IMPORT...")

    with psycopg.connect(DATABASE_URL) as connection:
        create_tables(connection)

        for table_name, (filename, file_type) in DATASETS.items():
            import_dataset(
                connection,
                table_name,
                filename,
                file_type
            )

        print("\nVERIFYING DATABASE TABLES...")

        with connection.cursor() as cursor:
            for table_name in DATASETS:
                cursor.execute(
                    f"SELECT COUNT(*) FROM {table_name}"
                )
                count = cursor.fetchone()[0]
                print(f"{table_name}: {count:,} records")

    print("\nHIGGS DATABASE IMPORT COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
