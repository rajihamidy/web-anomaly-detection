import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DB = BASE_DIR / "results" / "detection_history.db"
LOCAL_DB = BASE_DIR / "dashboard" / "realtime_detection.db"
def get_db_path():
    """Resolve the live detection database on every request.

    The live detector creates results/detection_history.db during/after
    the first detection cycle. Resolving this dynamically prevents the
    dashboard from permanently locking onto the old dashboard-local DB.
    """
    return RESULTS_DB if RESULTS_DB.exists() else LOCAL_DB


# Backward-compatible value for modules that import DB_PATH.
DB_PATH = get_db_path()


def get_connection():
    db_path = get_db_path()
    conn = sqlite3.connect(str(db_path), timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def get_tables(conn):
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' "
        "AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    return [r["name"] for r in rows]


def get_columns(conn, table):
    return [r["name"] for r in conn.execute(
        f'PRAGMA table_info("{table}")'
    ).fetchall()]


def find_detection_table(conn):
    candidates = []
    for table in get_tables(conn):
        cols = {c.lower() for c in get_columns(conn, table)}
        score = sum(points for key, points in [
            ("prediction", 5), ("detection", 5),
            ("attack_probability", 4), ("attack_prob", 4),
            ("confidence", 3), ("src_ip", 2), ("source_ip", 2),
            ("dst_ip", 2), ("destination_ip", 2)
        ] if key in cols)
        if score:
            try:
                count = conn.execute(
                    f'SELECT COUNT(*) FROM "{table}"'
                ).fetchone()[0]
            except Exception:
                count = 0
            candidates.append((score, count, table))
    return sorted(candidates, reverse=True)[0][2] if candidates else None


def _map(conn, table):
    return {c.lower(): c for c in get_columns(conn, table)}


def _find(cols, *names):
    for name in names:
        if name in cols:
            return cols[name]
    return None


def _is_attack(col):
    return (
        f'UPPER(CAST("{col}" AS TEXT)) IN '
        "('ATTACK','1','1.0')"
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
        "database": str(db_path)
    }

    db_path = get_db_path()
    if not db_path.exists():
        return result

    conn = get_connection()
    try:
        table = find_detection_table(conn)
        result["database_status"] = "CONNECTED"
        if not table:
            return result

        cols = _map(conn, table)
        total = conn.execute(
            f'SELECT COUNT(*) FROM "{table}"'
        ).fetchone()[0]

        attack_col = (
            cols.get("prediction") or cols.get("detection")
            or cols.get("result") or cols.get("classification")
        )

        attack = 0
        if attack_col:
            attack = conn.execute(
                f'SELECT COUNT(*) FROM "{table}" '
                f'WHERE {_is_attack(attack_col)}'
            ).fetchone()[0]

        result["total_detections"] = total
        result["attack_detections"] = attack
        result["normal_detections"] = max(total - attack, 0)
        result["attack_rate_percent"] = round(
            (attack / total * 100) if total else 0, 2
        )

        for table_name in get_tables(conn):
            if "alert" not in table_name.lower():
                continue
            try:
                result["total_alerts"] = conn.execute(
                    f'SELECT COUNT(*) FROM "{table_name}"'
                ).fetchone()[0]
                acols = _map(conn, table_name)
                status_col = acols.get("status")
                if status_col:
                    sql = (
                        f'SELECT COUNT(*) FROM "{table_name}" '
                        f'WHERE UPPER(CAST("{status_col}" AS TEXT)) '
                        "IN ('ACTIVE','OPEN','UNRESOLVED')"
                    )
                    result["active_alerts"] = conn.execute(sql).fetchone()[0]
                else:
                    result["active_alerts"] = result["total_alerts"]
                break
            except Exception:
                pass

        if result["total_alerts"] == 0:
            result["total_alerts"] = attack
            result["active_alerts"] = attack

        return result
    finally:
        conn.close()


def get_recent_detections(limit=50):
    db_path = get_db_path()
    if not db_path.exists():
        return []

    conn = get_connection()
    try:
        table = find_detection_table(conn)
        if not table:
            return []

        cols = _map(conn, table)
        source = _find(cols, "source", "source_ip", "src_ip", "src")
        destination = _find(cols, "destination", "destination_ip", "dst_ip", "dest")
        source_port = _find(cols, "source_port", "src_port")
        destination_port = _find(cols, "destination_port", "dst_port")
        protocol = _find(cols, "protocol", "proto")
        prediction = _find(cols, "prediction", "predicted_class")
        detection = _find(cols, "detection", "result", "classification")
        probability = _find(
            cols, "attack_probability", "attack_prob",
            "probability", "prob", "confidence"
        )
        timestamp = _find(
            cols, "timestamp", "detected_at",
            "created_at", "date_time", "datetime"
        )
        duration = _find(cols, "flow_duration", "duration")

        def part(col, alias, default):
            return f'"{col}" AS {alias}' if col else f"{default} AS {alias}"

        fields = [
            part(source, "source", "''"),
            part(destination, "destination", "''"),
            part(source_port, "source_port", "NULL"),
            part(destination_port, "destination_port", "NULL"),
            part(protocol, "protocol", "''"),
            part(prediction, "prediction", "NULL"),
            part(detection, "detection", "''"),
            part(probability, "probability", "NULL"),
            part(timestamp, "timestamp", "''"),
            part(duration, "flow_duration", "NULL")
        ]

        order_col = timestamp or "rowid"
        sql = (
            f'SELECT {", ".join(fields)} FROM "{table}" '
            f'ORDER BY "{order_col}" DESC LIMIT ?'
        )
        rows = conn.execute(sql, (int(limit),)).fetchall()

        output = []
        for row in rows:
            item = dict(row)

            p = item.get("prediction")
            if p is not None:
                text = str(p).strip().upper()
                if text in ("ATTACK", "1", "1.0"):
                    item["prediction"] = 1
                elif text in ("NORMAL", "BENIGN", "0", "0.0"):
                    item["prediction"] = 0
                else:
                    try:
                        item["prediction"] = int(float(text))
                    except Exception:
                        pass

            if item.get("probability") is not None:
                try:
                    item["probability"] = float(item["probability"])
                except Exception:
                    pass

            if not item.get("detection"):
                item["detection"] = (
                    "ATTACK" if item.get("prediction") == 1 else "NORMAL"
                )

            output.append(item)

        return output
    finally:
        conn.close()


def get_alerts(limit=50):
    db_path = get_db_path()
    if not db_path.exists():
        return []

    conn = get_connection()
    try:
        for table in get_tables(conn):
            if "alert" in table.lower():
                try:
                    sql = f'SELECT * FROM "{table}" ORDER BY rowid DESC LIMIT ?'
                    rows = conn.execute(sql, (int(limit),)).fetchall()
                    return [dict(r) for r in rows]
                except Exception:
                    pass
    finally:
        conn.close()

    return [
        x for x in get_recent_detections(max(50, limit))
        if x.get("prediction") == 1
        or str(x.get("detection", "")).upper() == "ATTACK"
    ][:limit]


def get_chart_data():
    s = get_summary()
    return {
        "labels": ["Normal Traffic", "Attack Traffic"],
        "values": [s["normal_detections"], s["attack_detections"]]
    }
