
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DB = BASE_DIR / "results" / "detection_history.db"
LOCAL_DB = BASE_DIR / "dashboard" / "realtime_detection.db"


def get_db_path():
    return RESULTS_DB if RESULTS_DB.exists() else LOCAL_DB


DB_PATH = get_db_path()


def get_connection():
    conn = sqlite3.connect(str(get_db_path()), timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def get_tables(conn):
    return [
        row["name"]
        for row in conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    ]


def get_columns(conn, table):
    return [
        row["name"]
        for row in conn.execute(f'PRAGMA table_info("{table}")').fetchall()
    ]


def _map(conn, table):
    return {name.lower(): name for name in get_columns(conn, table)}


def _find(cols, *names):
    for name in names:
        if name in cols:
            return cols[name]
    return None



def find_detection_table(conn):
    tables = get_tables(conn)

    # Prefer the table populated by the dashboard's TRUSTLab live detector.
    if "trustlab_detections" in tables:
        return "trustlab_detections"

    # Fallback for the other detector or older database layouts.
    if "detections" in tables:
        return "detections"

    # Keep the existing fallback logic below this point.
    candidates = []

    for table in tables:
        cols = {c.lower() for c in get_columns(conn, table)}

        score = sum([
            5 if "prediction" in cols else 0,
            5 if "detection" in cols else 0,
            4 if "attack_probability" in cols
                 or "attack_prob" in cols else 0,
            3 if "src_ip" in cols or "source_ip" in cols else 0,
            3 if "dst_ip" in cols or "destination_ip" in cols else 0,
        ])

        if score:
            candidates.append((score, table))

    if candidates:
        candidates.sort(reverse=True)
        return candidates[0][1]

    return None

def _is_attack(column):
    return (
        f'UPPER(TRIM(CAST("{column}" AS TEXT))) '
        "IN ('ATTACK', '1', '1.0')"
    )


def get_summary():
    db_path = get_db_path()
    result = {
        "total_detections": 0,
        "attack_detections": 0,
        "normal_detections": 0,
        "attack_rate_percent": 0.0,
        "total_alerts": 0,
        "active_alerts": 0,
        "database_status": "NOT FOUND",
        "database": str(db_path),
    }

    if not db_path.exists():
        return result

    conn = get_connection()
    try:
        result["database_status"] = "CONNECTED"
        table = find_detection_table(conn)
        if not table:
            return result

        cols = _map(conn, table)
        total = conn.execute(
            f'SELECT COUNT(*) FROM "{table}"'
        ).fetchone()[0]

        label_col = _find(
            cols, "prediction", "detection", "result", "classification"
        )
        attack = 0
        if label_col:
            attack = conn.execute(
                f'SELECT COUNT(*) FROM "{table}" '
                f'WHERE {_is_attack(label_col)}'
            ).fetchone()[0]

        result["total_detections"] = total
        result["attack_detections"] = attack
        result["normal_detections"] = max(0, total - attack)
        result["attack_rate_percent"] = round(
            attack * 100 / total, 2
        ) if total else 0.0

        # Count real alerts if an alerts table exists.
        for alert_table in get_tables(conn):
            if "alert" not in alert_table.lower():
                continue
            try:
                result["total_alerts"] = conn.execute(
                    f'SELECT COUNT(*) FROM "{alert_table}"'
                ).fetchone()[0]
                acols = _map(conn, alert_table)
                status_col = acols.get("status")
                if status_col:
                    result["active_alerts"] = conn.execute(
                        f'SELECT COUNT(*) FROM "{alert_table}" '
                        f'WHERE UPPER(CAST("{status_col}" AS TEXT)) '
                        "IN ('ACTIVE', 'OPEN', 'UNRESOLVED')"
                    ).fetchone()[0]
                else:
                    result["active_alerts"] = result["total_alerts"]
                break
            except sqlite3.Error:
                continue

        return result
    finally:
        conn.close()


def get_recent_detections(limit=50):
    if not get_db_path().exists():
        return []

    conn = get_connection()
    try:
        table = find_detection_table(conn)
        if not table:
            return []

        cols = _map(conn, table)

        source = _find(cols, "src_ip", "source_ip", "source", "src")
        destination = _find(
            cols, "dst_ip", "destination_ip", "destination", "dest"
        )
        source_port = _find(cols, "src_port", "source_port")
        destination_port = _find(cols, "dst_port", "destination_port")
        protocol = _find(cols, "protocol", "proto")
        prediction = _find(cols, "prediction", "predicted_class")
        detection = _find(cols, "detection", "result", "classification")
        probability = _find(
            cols, "attack_probability", "attack_prob",
            "probability", "prob", "confidence"
        )
        timestamp = _find(
            cols, "detection_time", "timestamp", "detected_at",
            "created_at", "date_time", "datetime"
        )
        duration = _find(cols, "flow_duration", "duration")

        def field(column, alias, default):
            if column:
                return f'"{column}" AS "{alias}"'
            return f'{default} AS "{alias}"'

        fields = [
            field(source, "source", "''"),
            field(destination, "destination", "''"),
            field(source_port, "source_port", "NULL"),
            field(destination_port, "destination_port", "NULL"),
            field(protocol, "protocol", "''"),
            field(prediction, "prediction", "NULL"),
            field(detection, "detection", "''"),
            field(probability, "probability", "NULL"),
            field(timestamp, "timestamp", "''"),
            field(duration, "flow_duration", "NULL"),
        ]

        order_column = timestamp or "id"
        if order_column == "id" and "id" not in cols:
            order_column = "rowid"

        rows = conn.execute(
            f'SELECT {", ".join(fields)} FROM "{table}" '
            f'ORDER BY "{order_column}" DESC LIMIT ?',
            (max(1, int(limit)),),
        ).fetchall()

        output = []
        for row in rows:
            item = dict(row)
            p = item["prediction"]

            if p is not None:
                value = str(p).strip().upper()
                if value in ("ATTACK", "1", "1.0"):
                    item["prediction"] = 1
                elif value in ("NORMAL", "BENIGN", "0", "0.0"):
                    item["prediction"] = 0
                else:
                    try:
                        item["prediction"] = int(float(value))
                    except (ValueError, TypeError):
                        pass

            if item["probability"] is not None:
                try:
                    item["probability"] = float(item["probability"])
                except (ValueError, TypeError):
                    pass

            if not item["detection"]:
                item["detection"] = (
                    "ATTACK" if item["prediction"] == 1 else "NORMAL"
                )

            output.append(item)

        return output
    finally:
        conn.close()


def get_alerts(limit=50):
    if not get_db_path().exists():
        return []

    conn = get_connection()
    try:
        for table in get_tables(conn):
            if "alert" not in table.lower():
                continue
            try:
                rows = conn.execute(
                    f'SELECT * FROM "{table}" '
                    "ORDER BY rowid DESC LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
                return [dict(row) for row in rows]
            except sqlite3.Error:
                continue
    finally:
        conn.close()

    return [
        row for row in get_recent_detections(max(50, limit))
        if row.get("prediction") == 1
        or str(row.get("detection", "")).upper() == "ATTACK"
    ][:limit]


def get_chart_data():
    summary = get_summary()
    return {
        "labels": ["Normal Traffic", "Attack Traffic"],
        "values": [
            summary["normal_detections"],
            summary["attack_detections"],
        ],
    }
