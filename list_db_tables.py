import sqlite3

db = sqlite3.connect("results/detection_history.db")

tables = db.execute("""
    SELECT name
    FROM sqlite_master
    WHERE type = 'table'
      AND name NOT LIKE 'sqlite_%'
""").fetchall()

print("Database tables:")
for row in tables:
    print(row[0])

db.close()
