from flask import Flask, render_template, jsonify
from pathlib import Path
from datetime import datetime
import json

from database import (
    get_db_path, get_summary, get_recent_detections,
    get_chart_data, get_alerts
)

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
STATUS_FILE = BASE_DIR / "results" / "pipeline_status.json"


def get_pipeline_status():
    status = {
        "system": "OFFLINE",
        "capture": "OFFLINE",
        "flow_extraction": "OFFLINE",
        "ml_detection": "OFFLINE",
        "database": "CONNECTED" if get_db_path().exists() else "NOT FOUND",
        "cycle": 0,
        "last_activity": None,
        "last_capture": None,
        "last_flow": None,
        "last_detection": None,
        "last_error": None
    }

    if STATUS_FILE.exists():
        try:
            with STATUS_FILE.open("r", encoding="utf-8") as f:
                status.update(json.load(f))
        except Exception as exc:
            status["last_error"] = str(exc)

    if status["system"] == "OFFLINE" and get_db_path().exists():
        try:
            import sqlite3
            conn = sqlite3.connect(str(get_db_path()))
            rows = conn.execute(
                "SELECT component,status,last_update FROM system_status"
            ).fetchall()
            conn.close()

            if rows:
                states = {r[0]: r[1] for r in rows}
                status["capture"] = states.get("capture", status["capture"])
                status["flow_extraction"] = states.get(
                    "flow_extraction", status["flow_extraction"]
                )
                status["ml_detection"] = states.get(
                    "ml_detection", status["ml_detection"]
                )
                status["last_activity"] = max(
                    (r[2] for r in rows if r[2]), default=None
                )
                status["system"] = (
                    "RUNNING"
                    if any(
                        str(v).upper()
                        in ("RUNNING", "ACTIVE", "CONNECTED")
                        for v in states.values()
                    )
                    else "STOPPED"
                )
        except Exception as exc:
            status["last_error"] = str(exc)

    last = status.get("last_activity")
    if last:
        parsed = None
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
            try:
                parsed = datetime.strptime(str(last), fmt)
                break
            except ValueError:
                pass

        if parsed and (datetime.now() - parsed).total_seconds() > 90:
            status["system"] = "OFFLINE"
            status["capture"] = "OFFLINE"
            status["flow_extraction"] = "OFFLINE"
            status["ml_detection"] = "OFFLINE"

    status["database"] = "CONNECTED" if get_db_path().exists() else "NOT FOUND"
    return status


@app.route("/")
def dashboard():
    return render_template("dashboard.html")


@app.route("/api/database-status")
def database_status():
    return jsonify({
        "status": "CONNECTED" if get_db_path().exists() else "NOT FOUND",
        "database": str(get_db_path())
    })


@app.route("/api/pipeline-status")
def pipeline_status():
    return jsonify(get_pipeline_status())


@app.route("/api/summary")
def summary():
    return jsonify(get_summary())


@app.route("/api/recent-detections")
def recent_detections():
    return jsonify({"detections": get_recent_detections(50)})


@app.route("/api/alerts")
def alerts():
    return jsonify({"alerts": get_alerts(50)})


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
        "last_detection": recent[0] if recent else None
    })


if __name__ == "__main__":
    print("=" * 70)
    print("REAL-TIME WEB APPLICATION ATTACK DETECTION DASHBOARD")
    print("=" * 70)
    print(f"Database : {get_db_path()}")
    print(f"Status   : {STATUS_FILE}")
    print("URL      : http://0.0.0.0:5000")
    print("=" * 70)
    app.run(host="0.0.0.0", port=5000, debug=True)
