"""
Persistent detection and alert database for the Master's real-time IDS project.
Uses SQLite so detection history survives detector restarts.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "results" / "detection_history.db"


class DetectionDatabase:
    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _initialize(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    detection_time TEXT NOT NULL,
                    flow_timestamp TEXT,
                    src_ip TEXT,
                    src_port INTEGER,
                    dst_ip TEXT,
                    dst_port INTEGER,
                    protocol TEXT,
                    prediction INTEGER NOT NULL,
                    detection TEXT NOT NULL,
                    attack_probability REAL NOT NULL,
                    detection_threshold REAL NOT NULL,
                    source_flow_file TEXT,
                    alert_id INTEGER,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    last_seen TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'NEW',
                    title TEXT NOT NULL,
                    description TEXT,
                    src_ip TEXT,
                    src_port INTEGER,
                    dst_ip TEXT,
                    dst_port INTEGER,
                    protocol TEXT,
                    attack_probability REAL,
                    source_flow_file TEXT,
                    occurrence_count INTEGER NOT NULL DEFAULT 1,
                    acknowledged_at TEXT,
                    resolved_at TEXT,
                    analyst_note TEXT
                );
                CREATE TABLE IF NOT EXISTS processed_files (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_flow_file TEXT NOT NULL UNIQUE,
                    processed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    detection_count INTEGER NOT NULL DEFAULT 0,
                    attack_count INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_processed_files_name
                    ON processed_files(source_flow_file);
                CREATE INDEX IF NOT EXISTS idx_detections_time
                    ON detections(detection_time);
                CREATE INDEX IF NOT EXISTS idx_detections_detection
                    ON detections(detection);
                CREATE INDEX IF NOT EXISTS idx_alerts_status
                    ON alerts(status);
                CREATE INDEX IF NOT EXISTS idx_alerts_created
                    ON alerts(created_at);
                """
            )

    @staticmethod
    def _int_or_none(value: Any) -> Optional[int]:
        try:
            if value is None or str(value).strip() == "":
                return None
            return int(float(value))
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _text_or_none(value: Any) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        return text if text else None

    def insert_detection(self, detection: Dict[str, Any], alert_id: Optional[int] = None) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO detections (
                    detection_time, flow_timestamp, src_ip, src_port,
                    dst_ip, dst_port, protocol, prediction, detection,
                    attack_probability, detection_threshold,
                    source_flow_file, alert_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    detection.get("detection_time"),
                    self._text_or_none(detection.get("flow_timestamp")),
                    self._text_or_none(detection.get("src_ip")),
                    self._int_or_none(detection.get("src_port")),
                    self._text_or_none(detection.get("dst_ip")),
                    self._int_or_none(detection.get("dst_port")),
                    self._text_or_none(detection.get("protocol")),
                    int(detection.get("prediction", 0)),
                    str(detection.get("detection", "UNKNOWN")),
                    float(detection.get("attack_probability", 0.0)),
                    float(detection.get("detection_threshold", 0.5)),
                    self._text_or_none(detection.get("source_flow_file")),
                    alert_id,
                ),
            )
            return int(cur.lastrowid)

    def create_alert(self, alert: Dict[str, Any]) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO alerts (
                    created_at, last_seen, severity, status, title,
                    description, src_ip, src_port, dst_ip, dst_port,
                    protocol, attack_probability, source_flow_file,
                    occurrence_count
                ) VALUES (?, ?, ?, 'NEW', ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    alert["created_at"],
                    alert["created_at"],
                    alert["severity"],
                    alert["title"],
                    alert.get("description"),
                    self._text_or_none(alert.get("src_ip")),
                    self._int_or_none(alert.get("src_port")),
                    self._text_or_none(alert.get("dst_ip")),
                    self._int_or_none(alert.get("dst_port")),
                    self._text_or_none(alert.get("protocol")),
                    float(alert.get("attack_probability", 0.0)),
                    self._text_or_none(alert.get("source_flow_file")),
                ),
            )
            return int(cur.lastrowid)

    def find_active_alert(self, src_ip: Optional[str], dst_ip: Optional[str], dst_port: Any,
                          protocol: Optional[str], since: str) -> Optional[sqlite3.Row]:
        with self._connect() as conn:
            return conn.execute(
                """
                SELECT * FROM alerts
                WHERE status IN ('NEW', 'ACKNOWLEDGED')
                  AND COALESCE(src_ip, '') = COALESCE(?, '')
                  AND COALESCE(dst_ip, '') = COALESCE(?, '')
                  AND COALESCE(dst_port, -1) = COALESCE(?, -1)
                  AND COALESCE(protocol, '') = COALESCE(?, '')
                  AND last_seen >= ?
                ORDER BY last_seen DESC LIMIT 1
                """,
                (
                    src_ip,
                    dst_ip,
                    self._int_or_none(dst_port),
                    protocol,
                    since,
                ),
            ).fetchone()

    def increment_alert(self, alert_id: int, seen_at: str, probability: float) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE alerts
                SET last_seen = ?,
                    occurrence_count = occurrence_count + 1,
                    attack_probability = MAX(attack_probability, ?)
                WHERE id = ?
                """,
                (seen_at, float(probability), int(alert_id)),
            )

    def update_alert_status(self, alert_id: int, status: str, analyst_note: Optional[str] = None) -> None:
        status = status.upper().strip()
        if status not in {"NEW", "ACKNOWLEDGED", "RESOLVED", "FALSE_POSITIVE"}:
            raise ValueError("Invalid alert status")
        with self._connect() as conn:
            if status == "ACKNOWLEDGED":
                conn.execute(
                    "UPDATE alerts SET status=?, acknowledged_at=CURRENT_TIMESTAMP, analyst_note=? WHERE id=?",
                    (status, analyst_note, int(alert_id)),
                )
            elif status in {"RESOLVED", "FALSE_POSITIVE"}:
                conn.execute(
                    "UPDATE alerts SET status=?, resolved_at=CURRENT_TIMESTAMP, analyst_note=? WHERE id=?",
                    (status, analyst_note, int(alert_id)),
                )
            else:
                conn.execute(
                    "UPDATE alerts SET status=?, analyst_note=? WHERE id=?",
                    (status, analyst_note, int(alert_id)),
                )

    def recent_detections(self, limit: int = 100) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM detections ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(row) for row in rows]

    def recent_alerts(self, limit: int = 100, active_only: bool = False) -> list[dict]:
        query = "SELECT * FROM alerts"
        params: Iterable[Any] = ()
        if active_only:
            query += " WHERE status IN ('NEW', 'ACKNOWLEDGED')"
        query += " ORDER BY id DESC LIMIT ?"
        params = (int(limit),)
        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
            return [dict(row) for row in rows]
    def is_file_processed(self, source_flow_file: str) -> bool:
        """Return True if this flow file has already been processed."""
        source_flow_file = self._text_or_none(source_flow_file)

        if not source_flow_file:
            return False

        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1
                FROM processed_files
                WHERE source_flow_file = ?
                LIMIT 1
                """,
                (source_flow_file,),
            ).fetchone()

        return row is not None

    def mark_file_processed(
        self,
        source_flow_file: str,
        detection_count: int,
        attack_count: int,
    ) -> bool:
        """Record a flow file as successfully processed."""
        source_flow_file = self._text_or_none(source_flow_file)

        if not source_flow_file:
            return False

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO processed_files (
                    source_flow_file,
                    detection_count,
                    attack_count
                )
                VALUES (?, ?, ?)
                """,
                (
                    source_flow_file,
                    int(detection_count),
                    int(attack_count),
                ),
            )

        return cur.rowcount > 0

    def processed_files_summary(self) -> dict:
        """Return statistics about processed flow files."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS files,
                    COALESCE(SUM(detection_count), 0) AS detections,
                    COALESCE(SUM(attack_count), 0) AS attacks
                FROM processed_files
                """
            ).fetchone()

        return {
            "processed_files": int(row["files"] or 0),
            "processed_detections": int(row["detections"] or 0),
            "processed_attacks": int(row["attacks"] or 0),
        }
    def summary(self) -> dict:
        with self._connect() as conn:
            detections = conn.execute(
                "SELECT COUNT(*) AS total, SUM(CASE WHEN detection='ATTACK' THEN 1 ELSE 0 END) AS attacks FROM detections"
            ).fetchone()
            alerts = conn.execute(
                "SELECT COUNT(*) AS total, SUM(CASE WHEN status IN ('NEW','ACKNOWLEDGED') THEN 1 ELSE 0 END) AS active FROM alerts"
            ).fetchone()
        total = int(detections["total"] or 0)
        attacks = int(detections["attacks"] or 0)
        return {
            "total_detections": total,
            "attack_detections": attacks,
            "normal_detections": total - attacks,
            "attack_rate_percent": (attacks / total * 100.0) if total else 0.0,
            "total_alerts": int(alerts["total"] or 0),
            "active_alerts": int(alerts["active"] or 0),
        }


if __name__ == "__main__":
    db = DetectionDatabase()

    print(f"Database: {db.db_path}")
    print()
    print("Detection summary:")
    print(db.summary())

    print()
    print("Processed-file summary:")
    print(db.processed_files_summary())