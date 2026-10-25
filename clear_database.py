import sqlite3

db_path = "results/detection_history.db"

conn = sqlite3.connect(db_path)

try:
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("BEGIN")

    for table in (
        "alerts",
        "detections",
        "trustlab_detections",
        "processed_files",
    ):
        conn.execute(f'DELETE FROM "{table}"')
        print(f"Cleared: {table}")

    conn.execute(
        "DELETE FROM sqlite_sequence "
        "WHERE name IN ('alerts', 'detections', "
        "'trustlab_detections', 'processed_files')"
    )

    conn.commit()
    print("\nDatabase records cleared successfully.")

except Exception:
    conn.rollback()
    raise

finally:
    conn.close()
