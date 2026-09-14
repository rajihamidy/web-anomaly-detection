import sqlite3

db = sqlite3.connect("results/detection_history.db")

detections = db.execute(
    "SELECT COUNT(*) FROM detections"
).fetchone()[0]

attacks = db.execute(
    "SELECT COUNT(*) FROM detections WHERE detection = 'ATTACK'"
).fetchone()[0]

alerts = db.execute(
    "SELECT COUNT(*) FROM alerts"
).fetchone()[0]

print("detections =", detections)
print("attacks    =", attacks)
print("alerts     =", alerts)

db.close()