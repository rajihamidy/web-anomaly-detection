"""Alert generation and lifecycle management for real-time detections."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Optional

from detection_database import DetectionDatabase


class AlertManager:
    def __init__(self, database: Optional[DetectionDatabase] = None, correlation_seconds: int = 300):
        self.db = database or DetectionDatabase()
        self.correlation_seconds = int(correlation_seconds)

    @staticmethod
    def severity(probability: float) -> str:
        probability = float(probability)
        if probability >= 0.90:
            return "CRITICAL"
        if probability >= 0.75:
            return "HIGH"
        if probability >= 0.60:
            return "MEDIUM"
        return "LOW"

    def process_detection(self, detection: dict[str, Any]) -> Optional[int]:
        if str(detection.get("detection", "")).upper() != "ATTACK":
            return None

        now = detection.get("detection_time") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        now_dt = datetime.strptime(now, "%Y-%m-%d %H:%M:%S")
        since = (now_dt - timedelta(seconds=self.correlation_seconds)).strftime("%Y-%m-%d %H:%M:%S")
        probability = float(detection.get("attack_probability", 0.0))
        severity = self.severity(probability)

        existing = self.db.find_active_alert(
            detection.get("src_ip"),
            detection.get("dst_ip"),
            detection.get("dst_port"),
            detection.get("protocol"),
            since,
        )
        if existing:
            self.db.increment_alert(existing["id"], now, probability)
            return int(existing["id"])

        src = detection.get("src_ip") or "Unknown source"
        dst = detection.get("dst_ip") or "Unknown destination"
        dst_port = detection.get("dst_port")
        title = f"{severity} web traffic attack detected"
        description = (
            f"Potential attack detected from {src} to {dst}"
            + (f":{dst_port}" if dst_port else "")
            + f" with model attack probability {probability:.4f}."
        )
        return self.db.create_alert({
            "created_at": now,
            "severity": severity,
            "title": title,
            "description": description,
            "src_ip": detection.get("src_ip"),
            "src_port": detection.get("src_port"),
            "dst_ip": detection.get("dst_ip"),
            "dst_port": detection.get("dst_port"),
            "protocol": detection.get("protocol"),
            "attack_probability": probability,
            "source_flow_file": detection.get("source_flow_file"),
        })

    def acknowledge(self, alert_id: int, note: Optional[str] = None) -> None:
        self.db.update_alert_status(alert_id, "ACKNOWLEDGED", note)

    def resolve(self, alert_id: int, note: Optional[str] = None) -> None:
        self.db.update_alert_status(alert_id, "RESOLVED", note)

    def mark_false_positive(self, alert_id: int, note: Optional[str] = None) -> None:
        self.db.update_alert_status(alert_id, "FALSE_POSITIVE", note)

    def active_alerts(self, limit: int = 100) -> list[dict]:
        return self.db.recent_alerts(limit=limit, active_only=True)