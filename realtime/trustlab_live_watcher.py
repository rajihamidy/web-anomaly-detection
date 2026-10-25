from pathlib import Path
import subprocess
import sys
import time
import json
from datetime import datetime

ROOT = Path(__file__).resolve().parent.parent
FLOW_DIR = ROOT / "flows"
DETECTOR = ROOT / "realtime" / "trustlab_realtime_detector.py"
STATUS_FILE = ROOT / "results" / "pipeline_status.json"

POLL_SECONDS = 3
STABLE_SCANS_REQUIRED = 2


def update_status(**updates):
    """Update pipeline status without discarding existing fields."""
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)

    try:
        if STATUS_FILE.exists():
            with STATUS_FILE.open("r", encoding="utf-8") as file:
                status = json.load(file)
        else:
            status = {}

        status.update(updates)
        status["last_activity"] = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        temp_file = STATUS_FILE.with_suffix(".tmp")
        with temp_file.open("w", encoding="utf-8") as file:
            json.dump(status, file, indent=2)

        temp_file.replace(STATUS_FILE)

    except (OSError, json.JSONDecodeError) as exc:
        print(f"Status update warning: {exc}")


def main():
    if not DETECTOR.exists():
        raise FileNotFoundError(
            f"TRUSTLab detector not found: {DETECTOR}"
        )

    FLOW_DIR.mkdir(parents=True, exist_ok=True)

    started_at = time.time()
    stable_state = {}
    processed = set()

    update_status(
        system="RUNNING",
        flow_extraction="RUNNING",
        ml_detection="WAITING",
        last_error=None
    )

    print("=" * 60)
    print("TRUSTLab LIVE FLOW WATCHER")
    print(f"Watching: {FLOW_DIR}")
    print("Waiting for new CICFlowMeter *_Flow.csv files...")
    print("Press Ctrl+C to stop.")
    print("=" * 60)

    try:
        while True:
            for path in sorted(FLOW_DIR.glob("*_Flow.csv")):
                try:
                    stat = path.stat()
                except OSError:
                    continue

                if stat.st_mtime < started_at or path in processed:
                    continue

                signature = (stat.st_size, stat.st_mtime_ns)
                previous = stable_state.get(path)

                if previous and previous[0] == signature:
                    stable_count = previous[1] + 1
                else:
                    stable_count = 0

                stable_state[path] = (signature, stable_count)

                if stable_count < STABLE_SCANS_REQUIRED:
                    continue

                print(
                    f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] "
                    f"New flow file: {path.name}"
                )
                print("Running TRUSTLab Independent RF...")

                update_status(
                    system="RUNNING",
                    flow_extraction="RUNNING",
                    ml_detection="RUNNING",
                    last_flow=str(path),
                    last_error=None
                )

                try:
                    result = subprocess.run(
                        [
                            sys.executable,
                            str(DETECTOR),
                            "--file",
                            str(path)
                        ],
                        cwd=str(ROOT),
                        text=True
                    )

                    if result.returncode == 0:
                        processed.add(path)

                        update_status(
                            system="RUNNING",
                            ml_detection="COMPLETED",
                            last_detection=datetime.now().strftime(
                                "%Y-%m-%d %H:%M:%S"
                            ),
                            last_error=None
                        )

                        print(f"TRUSTLab completed: {path.name}")

                    else:
                        update_status(
                            ml_detection="ERROR",
                            last_error=(
                                f"Detector failed for {path.name}; "
                                f"exit code {result.returncode}"
                            )
                        )

                        print(
                            f"TRUSTLab failed for {path.name}. "
                            "It will be retried."
                        )

                except OSError as exc:
                    update_status(
                        ml_detection="ERROR",
                        last_error=str(exc)
                    )
                    print(f"Could not start detector: {exc}")

            time.sleep(POLL_SECONDS)

    except KeyboardInterrupt:
        update_status(
            system="STOPPED",
            ml_detection="WAITING"
        )
        print("\nTRUSTLab watcher stopped.")


if __name__ == "__main__":
    main()
