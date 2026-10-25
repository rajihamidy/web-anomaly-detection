
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CAPTURE_DIR = PROJECT_ROOT / "captures"
FLOW_DIR = PROJECT_ROOT / "flows"
RESULT_DIR = PROJECT_ROOT / "results" / "realtime"
STATUS_FILE = PROJECT_ROOT / "results" / "pipeline_status.json"

MODEL_FILE = (
    PROJECT_ROOT
    / "models"
    / "trustlab_rf_independent_pipeline.joblib"
)

DETECTOR_SCRIPT = (
    PROJECT_ROOT
    / "realtime"
    / "trustlab_realtime_detector.py"
)

DEFAULT_INTERFACE = "5"
DEFAULT_CAPTURE_DURATION = 15
DEFAULT_POLL_INTERVAL = 2
DEFAULT_TSHARK = "tshark"

DEFAULT_CFM_COMMAND = str(
    PROJECT_ROOT
    / "CICFlowMeter"
    / "distribution_test"
    / "CICFlowMeter-4.0"
    / "bin"
    / "cfm.bat"
)


# ============================================================
# DISPLAY AND STATUS
# ============================================================

def print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def print_project_header() -> None:
    print_header("REAL-TIME WEB APPLICATION TRAFFIC ATTACK DETECTION")
    print(
        "\nMaster's Project:\n"
        "ANOMALY DETECTION IN WEB APPLICATION TRAFFIC "
        "FOR REAL-TIME CYBERATTACK DETECTION"
    )


def write_pipeline_status(
    system="RUNNING",
    capture=None,
    flow_extraction=None,
    ml_detection=None,
    cycle=0,
    last_error=None,
    **extra,
) -> None:
    """Update the pipeline status file used by the dashboard."""
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)

    database_file = PROJECT_ROOT / "results" / "detection_history.db"

    status = {
        "system": system,
        "capture": capture or "IDLE",
        "flow_extraction": flow_extraction or "IDLE",
        "ml_detection": ml_detection or "IDLE",
        "database": (
            "CONNECTED" if database_file.exists() else "NOT FOUND"
        ),
        "cycle": cycle,
        "last_activity": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "last_capture": extra.get("last_capture"),
        "last_flow": extra.get("last_flow"),
        "last_detection": extra.get("last_detection"),
        "last_error": last_error,
    }

    temporary_file = STATUS_FILE.with_suffix(".tmp")
    temporary_file.write_text(
        json.dumps(status, indent=2),
        encoding="utf-8",
    )
    temporary_file.replace(STATUS_FILE)


def create_directories() -> None:
    for directory in (CAPTURE_DIR, FLOW_DIR, RESULT_DIR):
        directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# ENVIRONMENT CHECKS
# ============================================================

def check_command(command: str, description: str) -> bool:
    print(f"Checking {description}...")

    try:
        result = subprocess.run(
            [command, "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )

        output = (result.stdout or result.stderr).strip()

        if result.returncode == 0:
            first_line = output.splitlines()[0] if output else command
            print(f"  OK: {first_line}")
            return True

    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        pass

    print(f"  ERROR: {description} is unavailable: {command}")
    return False


def check_model() -> bool:
    print("\nChecking model and detector...")

    required_files = (MODEL_FILE, DETECTOR_SCRIPT)
    missing = False

    for path in required_files:
        if not path.is_file():
            print(f"  MISSING: {path}")
            missing = True
        else:
            print(f"  OK: {path}")

    if missing:
        return False

    if MODEL_FILE.stat().st_size == 0:
        print("ERROR: The model file is empty.")
        return False

    return True


# ============================================================
# TSHARK CAPTURE
# ============================================================

def capture_traffic(
    interface: str,
    duration: int,
    tshark_command: str,
) -> Path | None:
    """Capture traffic and return the newly created PCAP path."""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    pcap_file = CAPTURE_DIR / f"live_capture_{timestamp}.pcap"

    write_pipeline_status(
        system="RUNNING",
        capture="RUNNING",
        flow_extraction="WAITING",
        ml_detection="WAITING",
        last_capture=str(pcap_file),
        last_flow=None,
        last_detection=None,
        last_error=None,
    )

    print_header("CAPTURING LIVE NETWORK TRAFFIC")
    print(f"Interface: {interface}")
    print(f"Duration : {duration} seconds")
    print(f"PCAP     : {pcap_file}")

    command = [
        tshark_command,
        "-i", str(interface),
        "-a", f"duration:{duration}",
        "-w", str(pcap_file),
    ]

    print("\nCommand:")
    print(" ".join(f'"{item}"' if " " in item else item for item in command))

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=duration + 60,
            check=False,
        )
    except subprocess.TimeoutExpired:
        message = "TShark capture timed out."
        print(f"ERROR: {message}")
        write_pipeline_status(
            system="ERROR",
            capture="ERROR",
            last_error=message,
        )
        return None
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"ERROR starting TShark: {exc}")
        write_pipeline_status(
            system="ERROR",
            capture="ERROR",
            last_error=str(exc),
        )
        return None

    if result.stderr.strip():
        print(result.stderr.strip())

    if result.returncode != 0:
        message = f"TShark exited with code {result.returncode}."
        print(f"ERROR: {message}")
        write_pipeline_status(
            system="ERROR",
            capture="ERROR",
            last_error=message,
        )
        return None

    if not pcap_file.is_file() or pcap_file.stat().st_size <= 24:
        message = "TShark did not produce a usable PCAP."
        print(f"ERROR: {message}")
        write_pipeline_status(
            system="ERROR",
            capture="ERROR",
            last_error=message,
        )
        return None

    print(f"\nCapture completed: {pcap_file.stat().st_size:,} bytes")

    write_pipeline_status(
        system="RUNNING",
        capture="COMPLETED",
        flow_extraction="WAITING",
        ml_detection="WAITING",
        last_capture=str(pcap_file),
        last_error=None,
    )

    return pcap_file


# ============================================================
# CICFLOWMETER FEATURE EXTRACTION
# ============================================================

def run_cicflowmeter(
    pcap_file: Path,
    flow_dir: Path,
    cfm_command: str,
) -> Path | None:
    """
    Convert the captured PCAP into a flow CSV.

    Prefer the exact expected output filename. If this CICFlowMeter
    installation uses a different filename, accept only a CSV created
    or changed during this invocation.
    """

    flow_dir.mkdir(parents=True, exist_ok=True)

    if not pcap_file.is_file() or pcap_file.stat().st_size <= 24:
        print("ERROR: PCAP is missing or too small.")
        return None

    expected_file = flow_dir / f"{pcap_file.name}_Flow.csv"

    # Record existing CSVs so old outputs are not selected accidentally.
    previous_files = {}

    for path in flow_dir.glob("*.csv"):
        try:
            stat = path.stat()
            previous_files[path.resolve()] = (
                stat.st_mtime_ns,
                stat.st_size,
            )
        except OSError:
            continue

    write_pipeline_status(
        system="RUNNING",
        capture="COMPLETED",
        flow_extraction="RUNNING",
        ml_detection="WAITING",
        last_capture=str(pcap_file),
        last_flow=None,
        last_error=None,
    )

    print_header("CICFLOWMETER FEATURE EXTRACTION")
    print(f"PCAP input : {pcap_file}")
    print(f"Flow output: {flow_dir}")

    command = [cfm_command, str(pcap_file), str(flow_dir)]

    print("\nCommand:")
    print(" ".join(f'"{item}"' if " " in item else item for item in command))

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    except subprocess.TimeoutExpired:
        message = "CICFlowMeter timed out after 180 seconds."
        print(f"ERROR: {message}")
        write_pipeline_status(
            system="ERROR",
            capture="COMPLETED",
            flow_extraction="ERROR",
            last_capture=str(pcap_file),
            last_error=message,
        )
        return None
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"ERROR starting CICFlowMeter: {exc}")
        write_pipeline_status(
            system="ERROR",
            capture="COMPLETED",
            flow_extraction="ERROR",
            last_capture=str(pcap_file),
            last_error=str(exc),
        )
        return None

    if result.stdout.strip():
        print("\nCICFlowMeter output:")
        print(result.stdout.strip())

    if result.stderr.strip():
        print("\nCICFlowMeter messages:")
        print(result.stderr.strip())

    if result.returncode != 0:
        message = f"CICFlowMeter exited with code {result.returncode}."
        print(f"ERROR: {message}")
        write_pipeline_status(
            system="ERROR",
            capture="COMPLETED",
            flow_extraction="ERROR",
            last_capture=str(pcap_file),
            last_error=message,
        )
        return None

    candidates = []

    # First check the expected filename.
    if expected_file.is_file():
        stat = expected_file.stat()
        old = previous_files.get(expected_file.resolve())

        if old is None or (stat.st_mtime_ns, stat.st_size) != old:
            candidates.append(expected_file.resolve())

    # Otherwise look for a newly created or changed CSV.
    if not candidates:
        for path in flow_dir.glob("*.csv"):
            try:
                stat = path.stat()
                old = previous_files.get(path.resolve())

                if old is None or (stat.st_mtime_ns, stat.st_size) != old:
                    if stat.st_size > 0:
                        candidates.append(path.resolve())
            except OSError:
                continue

    candidates = list(dict.fromkeys(candidates))

    if len(candidates) != 1:
        message = (
            "Could not identify exactly one newly generated flow CSV. "
            "Check the CICFlowMeter output and its filename."
        )
        print(f"ERROR: {message}")

        for path in candidates:
            print(f"Candidate: {path}")

        write_pipeline_status(
            system="ERROR",
            capture="COMPLETED",
            flow_extraction="ERROR",
            last_capture=str(pcap_file),
            last_error=message,
        )
        return None

    flow_file = Path(candidates[0])

    try:
        import pandas as pd
        preview = pd.read_csv(flow_file, nrows=2)
    except Exception as exc:
        print(f"ERROR: Cannot read generated flow CSV: {exc}")
        write_pipeline_status(
            system="ERROR",
            capture="COMPLETED",
            flow_extraction="ERROR",
            last_flow=str(flow_file),
            last_error=f"Unreadable flow CSV: {exc}",
        )
        return None

    if preview.empty and len(preview.columns) == 0:
        print("ERROR: Generated CSV contains no readable columns.")
        return None

    print("\nFresh flow CSV generated:")
    print(flow_file)
    print(f"Column count: {len(preview.columns)}")

    write_pipeline_status(
        system="RUNNING",
        capture="COMPLETED",
        flow_extraction="COMPLETED",
        ml_detection="WAITING",
        last_capture=str(pcap_file),
        last_flow=str(flow_file),
        last_error=None,
    )

    return flow_file


# ============================================================
# MACHINE-LEARNING DETECTOR
# ============================================================

def run_detector(flow_file: Path) -> bool:
    """Run the TrustLab detector against the newly generated flow CSV."""

    if not flow_file.is_file():
        print(f"ERROR: Flow CSV does not exist: {flow_file}")
        return False

    if not DETECTOR_SCRIPT.is_file():
        print(f"ERROR: Detector script not found: {DETECTOR_SCRIPT}")
        return False

    write_pipeline_status(
        system="RUNNING",
        capture="COMPLETED",
        flow_extraction="COMPLETED",
        ml_detection="RUNNING",
        last_flow=str(flow_file),
        last_error=None,
    )

    print_header("RUNNING TRUSTLAB RANDOM FOREST DETECTION")
    print(f"Flow CSV: {flow_file}")

    # This assumes realtime_detector.py supports --file.
    command = [
        sys.executable,
        str(DETECTOR_SCRIPT),
        "--file",
        str(flow_file),
    ]

    print("\nExecuting:")
    print(" ".join(f'"{item}"' if " " in item else item for item in command))

    try:
        result = subprocess.run(command, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"ERROR running detector: {exc}")
        write_pipeline_status(
            system="ERROR",
            capture="COMPLETED",
            flow_extraction="COMPLETED",
            ml_detection="ERROR",
            last_flow=str(flow_file),
            last_error=str(exc),
        )
        return False

    if result.returncode != 0:
        message = f"Detector exited with code {result.returncode}."
        print(f"ERROR: {message}")
        write_pipeline_status(
            system="ERROR",
            capture="COMPLETED",
            flow_extraction="COMPLETED",
            ml_detection="ERROR",
            last_flow=str(flow_file),
            last_error=message,
        )
        return False

    print("\nDetection process completed successfully.")

    write_pipeline_status(
        system="RUNNING",
        capture="COMPLETED",
        flow_extraction="COMPLETED",
        ml_detection="COMPLETED",
        last_flow=str(flow_file),
        last_detection=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        last_error=None,
    )

    return True


# ============================================================
# CLEANUP
# ============================================================

def cleanup_old_pcaps(max_files: int = 50) -> None:
    """Keep the most recent PCAP files."""

    files = sorted(
        CAPTURE_DIR.glob("*.pcap"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    for old_file in files[max_files:]:
        try:
            old_file.unlink()
            print(f"Removed old PCAP: {old_file.name}")
        except OSError as exc:
            print(f"WARNING: Could not remove {old_file.name}: {exc}")


# ============================================================
# ONE COMPLETE CYCLE
# ============================================================

def run_cycle(
    interface: str,
    duration: int,
    tshark_command: str,
    cfm_command: str,
    cycle_number: int = 0,
) -> bool:

    write_pipeline_status(
        system="RUNNING",
        capture="RUNNING",
        flow_extraction="WAITING",
        ml_detection="WAITING",
        cycle=cycle_number,
        last_error=None,
    )

    pcap_file = capture_traffic(
        interface=interface,
        duration=duration,
        tshark_command=tshark_command,
    )

    if pcap_file is None:
        return False

    flow_file = run_cicflowmeter(
        pcap_file=pcap_file,
        flow_dir=FLOW_DIR,
        cfm_command=cfm_command,
    )

    if flow_file is None:
        return False

    success = run_detector(flow_file)

    cleanup_old_pcaps()

    return success


# ============================================================
# CONTINUOUS MONITOR
# ============================================================

def continuous_monitor(
    interface: str,
    duration: int,
    tshark_command: str,
    cfm_command: str,
    interval: int,
) -> None:

    print_header("CONTINUOUS REAL-TIME DETECTION")
    print("TShark -> PCAP -> CICFlowMeter -> Flow CSV -> TrustLab Random Forest")
    print("Press CTRL+C to stop.")

    cycle_number = 0

    try:
        while True:
            cycle_number += 1
            print_header(f"DETECTION CYCLE #{cycle_number}")

            start_time = time.time()

            success = run_cycle(
                interface=interface,
                duration=duration,
                tshark_command=tshark_command,
                cfm_command=cfm_command,
                cycle_number=cycle_number,
            )

            elapsed = time.time() - start_time
            print(f"\nCycle processing time: {elapsed:.2f} seconds")

            if success:
                print(f"Cycle #{cycle_number} completed successfully.")
                write_pipeline_status(
                    system="RUNNING",
                    capture="WAITING",
                    flow_extraction="WAITING",
                    ml_detection="WAITING",
                    cycle=cycle_number,
                    last_error=None,
                )
            else:
                print(f"Cycle #{cycle_number} failed. Review the error above.")
                # Preserve the error from the failing stage.
                write_pipeline_status(
                    system="ERROR",
                    capture="ERROR",
                    flow_extraction="ERROR",
                    ml_detection="ERROR",
                    cycle=cycle_number,
                    last_error="One or more pipeline stages failed.",
                )

            if interval > 0:
                print(f"Waiting {interval} seconds before the next cycle...")
                time.sleep(interval)

    except KeyboardInterrupt:
        print_header("REAL-TIME PIPELINE STOPPED")
        print("Monitoring stopped by user.")

        write_pipeline_status(
            system="STOPPED",
            capture="IDLE",
            flow_extraction="IDLE",
            ml_detection="IDLE",
            cycle=cycle_number,
        )


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Real-time web application traffic attack detection."
    )

    parser.add_argument(
        "--interface",
        default=DEFAULT_INTERFACE,
        help=f"TShark interface number (default: {DEFAULT_INTERFACE})",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=DEFAULT_CAPTURE_DURATION,
        help=f"Capture duration in seconds (default: {DEFAULT_CAPTURE_DURATION})",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=DEFAULT_POLL_INTERVAL,
        help=f"Seconds between capture cycles (default: {DEFAULT_POLL_INTERVAL})",
    )
    parser.add_argument(
        "--tshark",
        default=DEFAULT_TSHARK,
        help="TShark executable or full path",
    )
    parser.add_argument(
        "--cfm",
        default=DEFAULT_CFM_COMMAND,
        help="Full path to CICFlowMeter cfm.bat",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run one capture, extraction, and detection cycle",
    )

    return parser.parse_args()


# ============================================================
# MAIN
# ============================================================

def main() -> int:
    args = parse_arguments()

    if args.duration <= 0:
        print("ERROR: --duration must be greater than zero.")
        return 2

    if args.interval < 0:
        print("ERROR: --interval cannot be negative.")
        return 2

    print_project_header()
    create_directories()

    write_pipeline_status(
        system="STARTING",
        capture="STARTING",
        flow_extraction="STARTING",
        ml_detection="STARTING",
        last_error=None,
    )

    if not check_model():
        write_pipeline_status(
            system="ERROR",
            last_error="TrustLab model or detector is missing.",
        )
        return 1

    if not check_command(args.tshark, "TShark"):
        write_pipeline_status(
            system="ERROR",
            capture="ERROR",
            last_error="TShark is unavailable.",
        )
        return 1

    cfm_path = Path(args.cfm)

    if not cfm_path.is_file():
        message = f"CICFlowMeter launcher not found: {cfm_path}"
        print(f"ERROR: {message}")
        print("Use --cfm to specify the correct cfm.bat path.")
        write_pipeline_status(
            system="ERROR",
            flow_extraction="ERROR",
            last_error=message,
        )
        return 1

    print_header("LIVE PIPELINE CONFIGURATION")
    print(f"Interface        : {args.interface}")
    print(f"Capture duration : {args.duration} seconds")
    print(f"Cycle interval   : {args.interval} seconds")
    print(f"TShark           : {args.tshark}")
    print(f"CICFlowMeter     : {args.cfm}")
    print(f"Capture folder   : {CAPTURE_DIR}")
    print(f"Flow folder      : {FLOW_DIR}")
    print(f"TrustLab model   : {MODEL_FILE}")

    if args.once:
        success = run_cycle(
            interface=args.interface,
            duration=args.duration,
            tshark_command=args.tshark,
            cfm_command=args.cfm,
            cycle_number=1,
        )

        if success:
            print_header("SINGLE REAL-TIME CYCLE COMPLETED")
            return 0

        print_header("SINGLE REAL-TIME CYCLE FAILED")
        return 1

    continuous_monitor(
        interface=args.interface,
        duration=args.duration,
        tshark_command=args.tshark,
        cfm_command=args.cfm,
        interval=args.interval,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
