
from pathlib import Path
from datetime import datetime
import json
import logging
import os
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CAPTURES = ROOT / "captures"
FLOWS = ROOT / "flows"

STATUS_FILE = RESULTS / "pipeline_status.json"
WATCHER = ROOT / "realtime" / "trustlab_live_watcher.py"
CFM_BAT = (
    ROOT
    / "CICFlowMeter"
    / "distribution_test"
    / "CICFlowMeter-4.0"
    / "bin"
    / "cfm.bat"
)

INTERFACE = os.environ.get("TRUSTLAB_INTERFACE", "5")
CAPTURE_SECONDS = 30
STOP_WAIT_SECONDS = 5
CFM_TIMEOUT_SECONDS = 300  # 5 minutes

_lock = threading.Lock()
_stop_event = threading.Event()
_worker = None
_tshark_process = None
_watcher_process = None


def log_message(message):
    """Append a timestamped message to the capture log."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS / "trustlab_capture.log"

    with log_path.open("a", encoding="utf-8") as log:
        log.write(
            f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] "
            f"{message}\n"
        )
        log.flush()


def update_status(**updates):
    """Update pipeline_status.json safely."""
    RESULTS.mkdir(parents=True, exist_ok=True)

    try:
        status = {}

        if STATUS_FILE.exists():
            status = json.loads(
                STATUS_FILE.read_text(encoding="utf-8")
            )

        status.update(updates)
        status["last_activity"] = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        temp = STATUS_FILE.with_suffix(".tmp")
        temp.write_text(
            json.dumps(status, indent=2),
            encoding="utf-8",
        )
        temp.replace(STATUS_FILE)

    except (OSError, json.JSONDecodeError):
        logging.exception("Unable to update pipeline status")


def capture_status():
    """Return the current capture-worker state."""
    with _lock:
        active = _worker is not None and _worker.is_alive()

    stopping = active and _stop_event.is_set()

    return {
        "active": active,
        "running": active and not stopping,
        "stopping": stopping,
        "interface": INTERFACE,
        "capture_seconds": CAPTURE_SECONDS,
    }


def start_capture():
    """Start the capture worker if one is not already running."""
    global _worker

    with _lock:
        if _worker is not None and _worker.is_alive():
            return False, "Capture is already running."

        if not WATCHER.is_file():
            return False, f"Watcher not found: {WATCHER}"

        if not CFM_BAT.is_file():
            return False, (
                f"CICFlowMeter launcher not found: {CFM_BAT}"
            )

        for directory in (CAPTURES, FLOWS, RESULTS):
            directory.mkdir(parents=True, exist_ok=True)

        _stop_event.clear()

        _worker = threading.Thread(
            target=_capture_worker,
            name="TRUSTLabCaptureWorker",
            daemon=True,
        )
        _worker.start()

    return True, "Capture start requested."


def stop_capture():
    """Request a graceful stop after the current process is stopped."""
    if not capture_status()["running"]:
        return False, "Capture is not running."

    _stop_event.set()

    # Stop TShark immediately if it is capturing packets.
    process = _tshark_process
    if process is not None and process.poll() is None:
        try:
            process.terminate()
        except OSError:
            logging.exception("Unable to terminate TShark")

    return True, "Capture stop requested."


def _stop_process(process, name):
    """Stop a child process and wait briefly for termination."""
    if process is None or process.poll() is not None:
        return

    try:
        process.terminate()
        process.wait(timeout=STOP_WAIT_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    except OSError:
        logging.exception("Unable to stop %s", name)



def _run_cicflowmeter(pcap):
    """Run CICFlowMeter through Windows' shell and verify its output."""
    import subprocess
    import time

    pcap = Path(pcap).resolve()
    cfm_bat = Path(CFM_BAT).resolve()
    flows_dir = Path(FLOWS).resolve()
    flow_csv = flows_dir / f"{pcap.name}_Flow.csv"
    log_path = ROOT / "results" / "trustlab_capture.log"

    if not cfm_bat.is_file():
        raise FileNotFoundError(
            f"CICFlowMeter batch file not found: {cfm_bat}"
        )

    if not pcap.is_file():
        raise FileNotFoundError(f"PCAP file not found: {pcap}")

    flows_dir.mkdir(parents=True, exist_ok=True)

    # Remove a previous result so an old CSV cannot be mistaken
    # for output from the current capture.
    if flow_csv.exists():
        flow_csv.unlink()

    command = f'call "{cfm_bat}" "{pcap}" "{flows_dir}"'

    with open(log_path, "a", encoding="utf-8", errors="replace") as log:
        log.write(
            f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"Starting CICFlowMeter for {pcap.name}\n"
        )
        log.write(f"Command: {command}\n")
        log.flush()

        # Let Python invoke the Windows command shell.
        # Do not add a second, manually constructed cmd.exe layer.
        result = subprocess.run(
            command,
            shell=True,
            cwd=str(ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=300,
            check=False,
        )

    if result.returncode != 0:
        raise RuntimeError(
            f"CICFlowMeter failed with exit code {result.returncode}. "
            f"See {log_path}"
        )

    if not flow_csv.is_file() or flow_csv.stat().st_size == 0:
        raise RuntimeError(
            f"CICFlowMeter exited successfully but did not create "
            f"the expected flow CSV: {flow_csv}"
        )

    return flow_csv

    # Allow for output naming variations, but only consider
    # files associated with this exact PCAP.
    candidates = sorted(
        FLOWS.glob(f"{pcap.name}*_Flow.csv"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    if candidates:
        return candidates[0]

    raise RuntimeError(
        f"CICFlowMeter completed but the expected flow CSV "
        f"was not found: {expected_flow}"
    )


def _capture_worker():
    """Capture packets, extract flows, and let the watcher detect them."""
    global _tshark_process, _watcher_process

    capture_log_path = RESULTS / "trustlab_capture.log"
    watcher_log_path = RESULTS / "trustlab_watcher.log"

    error_message = None
    was_stopped = False

    try:
        update_status(
            system="STARTING",
            capture="STARTING",
            flow_extraction="WAITING",
            ml_detection="WAITING",
            database="CONNECTED",
            last_error=None,
        )

        log_message("Starting TRUSTLab live watcher.")

        with watcher_log_path.open("a", encoding="utf-8") as watcher_log:
            _watcher_process = subprocess.Popen(
                [sys.executable, str(WATCHER)],
                cwd=str(ROOT),
                stdout=watcher_log,
                stderr=subprocess.STDOUT,
            )

        # Give the watcher a brief opportunity to start.
        time.sleep(1)

        if (
            _watcher_process is None
            or _watcher_process.poll() is not None
        ):
            raise RuntimeError(
                "The live watcher exited during startup. "
                "Check results/trustlab_watcher.log."
            )

        update_status(
            system="RUNNING",
            capture="RUNNING",
            flow_extraction="WAITING",
            ml_detection="WAITING",
            last_error=None,
        )

        while not _stop_event.is_set():
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            pcap = CAPTURES / f"trustlab_live_{stamp}.pcap"

            update_status(
                capture="RUNNING",
                flow_extraction="WAITING",
                last_capture=str(pcap),
                last_error=None,
            )

            log_message(
                f"Starting TShark capture: {pcap.name}"
            )

            with capture_log_path.open("a", encoding="utf-8") as log:
                _tshark_process = subprocess.Popen(
                    [
                        "tshark",
                        "-i", INTERFACE,
                        "-a", f"duration:{CAPTURE_SECONDS}",
                        "-w", str(pcap),
                    ],
                    cwd=str(ROOT),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )

                while _tshark_process.poll() is None:
                    if _stop_event.wait(0.5):
                        _stop_process(_tshark_process, "TShark")
                        break

                capture_code = _tshark_process.wait()
                _tshark_process = None

            if _stop_event.is_set():
                was_stopped = True
                break

            if capture_code != 0:
                raise RuntimeError(
                    f"TShark exited with code {capture_code}. "
                    "Check results/trustlab_capture.log."
                )

            if not pcap.is_file() or pcap.stat().st_size <= 24:
                raise RuntimeError(
                    f"Capture file is missing or empty: {pcap}"
                )

            update_status(
                capture="COMPLETED",
                flow_extraction="RUNNING",
                last_error=None,
            )

            flow_csv = _run_cicflowmeter(pcap)

            log_message(
                f"Flow extraction completed: {flow_csv.name}"
            )

            update_status(
                flow_extraction="COMPLETED",
                last_flow=str(flow_csv),
                last_error=None,
            )

            # The watcher is responsible for processing new CSV files.
            # WAITING avoids claiming a prediction has completed when
            # the controller has only confirmed flow extraction.
            update_status(
                ml_detection="WAITING",
            )

            if (
                _watcher_process is None
                or _watcher_process.poll() is not None
            ):
                raise RuntimeError(
                    "The live watcher stopped unexpectedly. "
                    "Check results/trustlab_watcher.log."
                )

            # Allow the watcher to notice and process the new CSV.
            if _stop_event.wait(2):
                was_stopped = True
                break

    except subprocess.TimeoutExpired:
        error_message = (
            "CICFlowMeter exceeded the 300-second timeout. "
            "Check results/trustlab_capture.log."
        )
        logging.exception(error_message)

    except Exception as exc:
        error_message = str(exc)
        logging.exception("TRUSTLab capture worker failed")
        log_message(f"ERROR: {error_message}")

    finally:
        _stop_process(_tshark_process, "TShark")
        _tshark_process = None

        _stop_process(_watcher_process, "live watcher")
        _watcher_process = None

        if error_message:
            update_status(
                system="ERROR",
                capture="ERROR",
                flow_extraction="ERROR",
                last_error=error_message,
            )
        elif was_stopped or _stop_event.is_set():
            update_status(
                system="STOPPED",
                capture="STOPPED",
                flow_extraction="STOPPED",
                ml_detection="WAITING",
                last_error=None,
            )
            log_message("TRUSTLab capture stopped.")
        else:
            update_status(
                system="STOPPED",
                capture="STOPPED",
                flow_extraction="WAITING",
                last_error=None,
            )

        log_message("Capture worker exited.")
