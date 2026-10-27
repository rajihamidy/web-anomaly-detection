from flask import Flask, render_template, jsonify
from pathlib import Path
from datetime import datetime
import json
import sqlite3
import logging

from database import (
    get_db_path,
    get_summary,
    get_recent_detections,
    get_chart_data,
    get_alerts,
)
from capture_controller import (
    start_capture,
    stop_capture,
    capture_status,
)

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

logging.basicConfig(level=logging.INFO)

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
STATUS_FILE = RESULTS_DIR / "pipeline_status.json"
TRUSTLAB_DB = RESULTS_DIR / "detection_history.db"

TRUSTLAB_MODEL_NAME = "Independent Random Forest"


# ---------------------------------------------------------
# PIPELINE STATUS
# ---------------------------------------------------------

def get_pipeline_status():
    """
    Read the current pipeline status from pipeline_status.json.
    If the file is unavailable, attempt to read system_status
    from the application's main database.
    """

    status = {
        "system": "OFFLINE",
        "capture": "OFFLINE",
        "flow_extraction": "OFFLINE",
        "ml_detection": "OFFLINE",
        "database": (
            "CONNECTED" if get_db_path().exists() else "NOT FOUND"
        ),
        "cycle": 0,
        "last_activity": None,
        "last_capture": None,
        "last_flow": None,
        "last_detection": None,
        "last_error": None,
    }

    # Prefer the live pipeline status file.
    if STATUS_FILE.exists():
        try:
            with STATUS_FILE.open("r", encoding="utf-8") as file:
                file_status = json.load(file)

            if isinstance(file_status, dict):
                status.update(file_status)

        except (OSError, json.JSONDecodeError) as exc:
            status["last_error"] = (
                f"Could not read pipeline status: {exc}"
            )
            app.logger.warning(status["last_error"])

    # If the status file says OFFLINE, try the system_status table.
    if (
        str(status.get("system", "OFFLINE")).upper() == "OFFLINE"
        and get_db_path().exists()
    ):
        conn = None

        try:
            conn = sqlite3.connect(
                str(get_db_path()),
                timeout=10,
            )

            table_exists = conn.execute("""
                SELECT 1
                FROM sqlite_master
                WHERE type = 'table'
                  AND name = 'system_status'
            """).fetchone()

            if table_exists:
                rows = conn.execute("""
                    SELECT component, status, last_update
                    FROM system_status
                """).fetchall()

                if rows:
                    states = {
                        str(row[0]).lower(): str(row[1]).upper()
                        for row in rows
                    }

                    status["capture"] = states.get(
                        "capture", status["capture"]
                    )
                    status["flow_extraction"] = states.get(
                        "flow_extraction",
                        status["flow_extraction"],
                    )
                    status["ml_detection"] = states.get(
                        "ml_detection",
                        status["ml_detection"],
                    )

                    activity_times = [
                        row[2] for row in rows if row[2]
                    ]

                    if activity_times:
                        status["last_activity"] = max(activity_times)

                    active_states = {
                        "RUNNING",
                        "ACTIVE",
                        "CONNECTED",
                    }

                    status["system"] = (
                        "RUNNING"
                        if any(
                            value in active_states
                            for value in states.values()
                        )
                        else "STOPPED"
                    )

        except sqlite3.Error as exc:
            app.logger.warning(
                "Could not read system_status table: %s", exc
            )

        finally:
            if conn is not None:
                conn.close()

    # Mark a pipeline as offline if its last activity is stale.
    last_activity = status.get("last_activity")

    if last_activity:
        parsed_time = None

        for fmt in (
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%dT%H:%M:%S",
        ):
            try:
                parsed_time = datetime.strptime(
                    str(last_activity), fmt
                )
                break
            except ValueError:
                continue

        if parsed_time is not None:
            age_seconds = (
                datetime.now() - parsed_time
            ).total_seconds()

            if age_seconds > 90:
                status["system"] = "OFFLINE"
                status["capture"] = "OFFLINE"
                status["flow_extraction"] = "OFFLINE"
                status["ml_detection"] = "OFFLINE"

    status["database"] = (
        "CONNECTED" if get_db_path().exists() else "NOT FOUND"
    )

    return status


# ---------------------------------------------------------
# MAIN DASHBOARD
# ---------------------------------------------------------

@app.route("/")
def dashboard():
    return render_template("dashboard.html")


# ---------------------------------------------------------
# DATABASE STATUS
# ---------------------------------------------------------

@app.route("/api/database-status")
def database_status():
    db_path = get_db_path()

    return jsonify({
        "status": "CONNECTED" if db_path.exists() else "NOT FOUND",
        "database": str(db_path),
    })


# ---------------------------------------------------------
# PIPELINE STATUS
# ---------------------------------------------------------

@app.route("/api/pipeline-status")
def pipeline_status():
    return jsonify(get_pipeline_status())


# ---------------------------------------------------------
# EXISTING DASHBOARD API ROUTES
# ---------------------------------------------------------

@app.route("/api/summary")
def summary():
    return jsonify(get_summary())


@app.route("/api/recent-detections")
def recent_detections():
    return jsonify({
        "detections": get_recent_detections(50)
    })


@app.route("/api/alerts")
def alerts():
    return jsonify({
        "alerts": get_alerts(50)
    })


@app.route("/api/chart-data")
def chart_data():
    return jsonify(get_chart_data())


@app.route("/api/dashboard")
def dashboard_data():
    recent = get_recent_detections(50)

    return jsonify({
        "summary": get_summary(),
        "recent_detections": recent,
        "alerts": get_alerts(50),
        "chart": get_chart_data(),
        "pipeline": get_pipeline_status(),
        "last_detection": recent[0] if recent else None,
    })


# ---------------------------------------------------------
# INDEPENDENT RANDOM FOREST DETECTION API
# ---------------------------------------------------------

@app.route("/api/trustlab/detections")
def trustlab_detections():
    """
    Return detection history from trustlab_detections only.

    This endpoint does not combine TRUSTLab records with the
    existing dashboard's detection history.
    """

    empty_response = {
        "model": TRUSTLAB_MODEL_NAME,
        "summary": {
            "total_detections": 0,
            "attack_detections": 0,
            "normal_detections": 0,
        },
        "pipeline_status": get_pipeline_status(),
        "detections": [],
    }

    if not TRUSTLAB_DB.exists():
        return jsonify(empty_response)

    conn = None

    try:
        conn = sqlite3.connect(
            str(TRUSTLAB_DB),
            timeout=10,
        )
        conn.row_factory = sqlite3.Row

        table_exists = conn.execute("""
            SELECT 1
            FROM sqlite_master
            WHERE type = 'table'
              AND name = 'trustlab_detections'
        """).fetchone()

        if not table_exists:
            return jsonify(empty_response)

        # Count the records in the independent detector's table.
        counts = conn.execute("""
            SELECT
                COUNT(*) AS total,
                SUM(
                    CASE
                        WHEN UPPER(TRIM(COALESCE(detection, ''))) LIKE '%ATTACK%'
                            OR (
                                TRIM(CAST(prediction AS TEXT)) = '1'
                                AND UPPER(TRIM(COALESCE(detection, '')))
                                    NOT LIKE '%NORMAL%'
                                AND UPPER(TRIM(COALESCE(detection, '')))
                                    NOT LIKE '%BENIGN%'
                            )
                        THEN 1 ELSE 0
                    END
                ) AS attacks,
                SUM(
                    CASE
                        WHEN UPPER(TRIM(COALESCE(detection, ''))) LIKE '%NORMAL%'
                            OR UPPER(TRIM(COALESCE(detection, ''))) LIKE '%BENIGN%'
                            OR (
                                TRIM(CAST(prediction AS TEXT)) = '0'
                                AND TRIM(COALESCE(detection, '')) = ''
                            )
                        THEN 1 ELSE 0
                    END
                ) AS normal
            FROM trustlab_detections
        """).fetchone()

        total = counts["total"] or 0
        attacks = counts["attacks"] or 0
        normal = counts["normal"] or 0

        # Retrieve the most recent records for display.
        records = conn.execute("""
            SELECT
                detection_time,
                src_ip,
                src_port,
                dst_ip,
                dst_port,
                protocol,
                prediction,
                detection,
                attack_probability,
                detection_threshold,
                source_flow_file,
                model_name
            FROM trustlab_detections
            ORDER BY id DESC
            LIMIT 100
        """).fetchall()

        return jsonify({
            "model": TRUSTLAB_MODEL_NAME,
            "summary": {
                "total_detections": total,
                "attack_detections": attacks,
                "normal_detections": normal,
            },
            "pipeline_status": get_pipeline_status(),
            "detections": [
                dict(record) for record in records
            ],
        })

    except sqlite3.Error as exc:
        app.logger.exception(
            "Could not retrieve independent detector history"
        )

        return jsonify({
            "error": "Could not retrieve detection history.",
            "details": str(exc),
            "model": TRUSTLAB_MODEL_NAME,
            "summary": {
                "total_detections": 0,
                "attack_detections": 0,
                "normal_detections": 0,
            },
            "pipeline_status": get_pipeline_status(),
            "detections": [],
        }), 500

    finally:
        if conn is not None:
            conn.close()


# ---------------------------------------------------------
# LIVE CAPTURE CONTROL
# ---------------------------------------------------------

@app.route("/api/capture/status", methods=["GET"])
def capture_control_status():
    return jsonify({
        "capture_control": capture_status(),
        "pipeline": get_pipeline_status(),
    })


@app.route("/api/capture/start", methods=["POST"])
def capture_control_start():
    success, message = start_capture()

    return jsonify({
        "success": success,
        "message": message,
        "capture_control": capture_status(),
        "pipeline": get_pipeline_status(),
    }), 200 if success else 409


@app.route("/api/capture/stop", methods=["POST"])
def capture_control_stop():
    success, message = stop_capture()

    return jsonify({
        "success": success,
        "message": message,
        "capture_control": capture_status(),
        "pipeline": get_pipeline_status(),
    }), 200 if success else 409

# ---------------------------------------------------------
# HEALTH CHECK
# ---------------------------------------------------------

@app.route("/api/health")
def health():
    return jsonify({
        "status": "OK",
        "application": "Real-Time Web Traffic Security Monitor",
        "pipeline": get_pipeline_status(),
        "database_exists": get_db_path().exists(),
        "independent_detection_database_exists": TRUSTLAB_DB.exists(),
    })


# ---------------------------------------------------------
# APPLICATION ENTRY POINT
# ---------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("REAL-TIME WEB TRAFFIC SECURITY MONITOR")
    print("=" * 70)
    print(f"Main database : {get_db_path()}")
    print(f"Detection DB  : {TRUSTLAB_DB}")
    print(f"Status file   : {STATUS_FILE}")
    print("Dashboard URL : http://127.0.0.1:5000")
    print("=" * 70)

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
    )
