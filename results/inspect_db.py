import sqlite3

DB_PATH = "results/detection_history.db"

conn = sqlite3.connect(DB_PATH)

tables = conn.execute("""
    SELECT name, sql
    FROM sqlite_master
    WHERE type = 'table'
""").fetchall()

print("\n==============================================")
print("DATABASE TABLES")
print("==============================================")

for name, sql in tables:
    print(f"\nTABLE: {name}")
    print("----------------------------------------------")
    print(sql)

    columns = conn.execute(
        f'PRAGMA table_info("{name}")'
    ).fetchall()

    print("\nCOLUMNS:")
    for column in columns:
        print(
            f"  {column[1]} "
            f"({column[2]})"
        )

    count = conn.execute(
        f'SELECT COUNT(*) FROM "{name}"'
    ).fetchone()[0]

    print(f"\nROW COUNT: {count}")

conn.close()

print("\n==============================================")
print("DONE")
print("==============================================")