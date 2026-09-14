"""
LIVE FLOW PIPELINE
==================

Master's Project:
ANOMALY DETECTION IN WEB APPLICATION TRAFFIC
FOR REAL-TIME CYBERATTACK DETECTION

Pipeline:

    tshark
       |
       v
    PCAP capture
       |
       v
    CICFlowMeter
       |
       v
    Flow CSV
       |
       v
    realtime_detector.py
       |
       v
    NORMAL / ATTACK

This script continuously:

1. Captures network traffic with tshark.
2. Saves the traffic as PCAP.
3. Converts the PCAP into CICFlowMeter flow CSV.
4. Runs the trained ML pipeline.
5. Saves detection results.
6. Repeats continuously.

Windows implementation.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


# ============================================================================
# PROJECT PATHS
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REALTIME_DIR = PROJECT_ROOT / "realtime"
CAPTURE_DIR = PROJECT_ROOT / "captures"
FLOW_DIR = PROJECT_ROOT / "flows"
RESULT_DIR = PROJECT_ROOT / "results" / "realtime"
STATUS_FILE = PROJECT_ROOT / "results" / "pipeline_status.json"

MODEL_FILE = (
    PROJECT_ROOT
    / "models"
    / "web_attack_detection_pipeline.joblib"
)

DETECTOR_SCRIPT = (
    REALTIME_DIR
    / "realtime_detector.py"
)


# ============================================================================
# DEFAULT CONFIGURATION
# ============================================================================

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


# ============================================================================
# DISPLAY
# ============================================================================

def print_header(title: str):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def print_project_header():
    print_header(
        "REAL-TIME WEB APPLICATION TRAFFIC ATTACK DETECTION"
    )

    print()
    print("Master's Project:")
    print(
        "ANOMALY DETECTION IN WEB APPLICATION TRAFFIC "
        "FOR REAL-TIME CYBERATTACK DETECTION"
    )


# ============================================================================
# DIRECTORY SETUP
# ============================================================================

def write_pipeline_status(system="RUNNING", capture=None, flow_extraction=None, ml_detection=None, cycle=0, last_error=None, **extra):
    """Publish live pipeline state for the Flask dashboard."""
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    status = {
        "system": system,
        "capture": capture or "IDLE",
        "flow_extraction": flow_extraction or "IDLE",
        "ml_detection": ml_detection or "IDLE",
        "database": "CONNECTED" if (PROJECT_ROOT / "results" / "detection_history.db").exists() else "NOT FOUND",
        "cycle": cycle,
        "last_activity": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "last_capture": extra.get("last_capture"),
        "last_flow": extra.get("last_flow"),
        "last_detection": extra.get("last_detection"),
        "last_error": last_error
    }
    tmp = STATUS_FILE.with_suffix(".tmp")
    import json
    tmp.write_text(json.dumps(status, indent=2), encoding="utf-8")
    tmp.replace(STATUS_FILE)


def create_directories():
    """
    Create directories required by the live pipeline.
    """

    CAPTURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FLOW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================================
# COMMAND CHECK
# ============================================================================

def check_command(command: str, description: str):
    """
    Check whether a command is available.
    """

    print(f"Checking {description}...")

    try:

        result = subprocess.run(
            [command, "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10
        )

        if result.returncode == 0:

            first_line = (
                result.stdout.strip().splitlines()[0]
                if result.stdout.strip()
                else command
            )

            print(f"  OK: {first_line}")
            return True

    except (
        FileNotFoundError,
        subprocess.TimeoutExpired,
        OSError
    ):
        pass

    print(
        f"  ERROR: {command} was not found."
    )

    return False


# ============================================================================
# MODEL CHECK
# ============================================================================

def check_model():
    """
    Verify that the trained ML pipeline exists.
    """

    print()
    print("Checking trained ML pipeline...")

    if not MODEL_FILE.exists():

        print()
        print("ERROR:")
        print(
            f"Model not found:\n{MODEL_FILE}"
        )

        return False

    size = MODEL_FILE.stat().st_size

    print(f"  Model: {MODEL_FILE}")
    print(f"  Size : {size:,} bytes")

    if size == 0:

        print()
        print("ERROR:")
        print("The model file is empty.")

        return False

    print("  OK: trained pipeline exists.")

    return True


# ============================================================================
# TSHARK CAPTURE
# ============================================================================

def capture_traffic(
    interface: str,
    duration: int,
    tshark_command: str
):
    """
    Capture network traffic using tshark.

    Returns:
        Path to generated PCAP file.
    """

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    pcap_file = (
        CAPTURE_DIR
        / f"live_capture_{timestamp}.pcap"
    )

    write_pipeline_status(system="RUNNING", capture="RUNNING", flow_extraction="WAITING", ml_detection="WAITING", last_capture=str(pcap_file))

    print_header(
        "CAPTURING LIVE NETWORK TRAFFIC"
    )

    print(f"Interface : {interface}")
    print(f"Duration  : {duration} seconds")
    print(f"Output    : {pcap_file}")

    print()
    print(
        "Capture started..."
    )

    command = [
        tshark_command,
        "-i",
        str(interface),
        "-a",
        f"duration:{duration}",
        "-w",
        str(pcap_file)
    ]

    print()
    print(
        "Command:"
    )

    print(
        " ".join(
            f'"{x}"' if " " in x else x
            for x in command
        )
    )

    try:

        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

    except FileNotFoundError:

        print()
        print(
            "ERROR: tshark was not found."
        )

        return None

    if result.returncode != 0:

        print()
        print(
            "ERROR: tshark capture failed."
        )

        if result.stderr:
            print(result.stderr)

        return None

    if not pcap_file.exists():

        print()
        print(
            "ERROR: tshark finished but no PCAP was created."
        )

        return None

    file_size = pcap_file.stat().st_size

    print()
    print(
        "Capture completed successfully."
    )

    print(
        f"PCAP size: {file_size:,} bytes"
    )
    write_pipeline_status(system="RUNNING", capture="COMPLETED", flow_extraction="RUNNING", ml_detection="WAITING", last_capture=str(pcap_file))

    return pcap_file


# ============================================================================
# CICFLOWMETER
# ============================================================================

def run_cicflowmeter(
    pcap_file: Path,
    flow_dir: Path,
    cfm_command: str
):
    """
    Convert PCAP to CICFlowMeter CSV.

    The original CICFlowMeter command-line interface accepts
    an input PCAP/folder and an output folder.

    Example:

        cfm.bat "captures" "flows"

    """

    write_pipeline_status(system="RUNNING", capture="COMPLETED", flow_extraction="RUNNING", ml_detection="WAITING", last_flow=str(pcap_file))

    print_header(
        "CICFLOWMETER FEATURE EXTRACTION"
    )

    print(f"PCAP input : {pcap_file}")
    print(f"Flow output: {flow_dir}")

    print()
    print(
        "Converting PCAP into CICFlowMeter flow features..."
    )

    # CICFlowMeter's Cmd class accepts an input PCAP path
    # and an output directory.
    command = [
        cfm_command,
        str(pcap_file),
        str(flow_dir)
    ]

    print()
    print("Command:")

    print(
        " ".join(
            f'"{x}"' if " " in x else x
            for x in command
        )
    )

    try:

        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

    except FileNotFoundError:

        print()
        print(
            f"ERROR: CICFlowMeter command not found: "
            f"{cfm_command}"
        )

        print()
        print(
            "Use --cfm to provide the complete path "
            "to cfm.bat."
        )

        return None

    if result.stdout.strip():

        print()
        print("CICFlowMeter output:")
        print(result.stdout)

    if result.stderr.strip():

        print()
        print("CICFlowMeter messages:")
        print(result.stderr)

    if result.returncode != 0:

        print()
        print(
            "ERROR: CICFlowMeter failed."
        )

        return None

    # ------------------------------------------------------------------------
    # Find generated CSV.
    # ------------------------------------------------------------------------

    expected_name = (
        pcap_file.name + "_Flow.csv"
    )

    expected_file = (
        flow_dir
        / expected_name
    )

    if expected_file.exists():

        print()
        print(
            "Flow CSV generated:"
        )

        print(expected_file)

        return expected_file

    # ------------------------------------------------------------------------
    # CICFlowMeter installations can produce slightly different filenames.
    # Search for the most recently generated CSV.
    # ------------------------------------------------------------------------

    csv_files = list(
        flow_dir.glob("*.csv")
    )

    if not csv_files:

        print()
        print(
            "ERROR:"
        )

        print(
            "CICFlowMeter completed but no CSV "
            "flow file was found."
        )

        return None

    csv_files.sort(
        key=lambda p: p.stat().st_mtime,
        reverse=True
    )

    flow_file = csv_files[0]

    print()
    print(
        "Flow CSV detected:"
    )

    print(flow_file)

    return flow_file


# ============================================================================
# RUN ML DETECTOR
# ============================================================================

def run_detector(flow_file: Path):
    """
    Run the existing realtime_detector.py against
    the newly generated CICFlowMeter CSV.
    """

    write_pipeline_status(system="RUNNING", capture="COMPLETED", flow_extraction="COMPLETED", ml_detection="RUNNING", last_flow=str(flow_file))

    print_header(
        "RUNNING MACHINE-LEARNING ATTACK DETECTION"
    )

    print(
        f"Flow CSV: {flow_file}"
    )

    if not DETECTOR_SCRIPT.exists():

        print()
        print(
            "ERROR:"
        )

        print(
            f"Detector script not found:\n"
            f"{DETECTOR_SCRIPT}"
        )

        return False

    command = [
    sys.executable,
    str(DETECTOR_SCRIPT),
    str(flow_file)
]

    print()
    print("Executing:")

    print(
        " ".join(
            f'"{x}"' if " " in x else x
            for x in command
        )
    )

    print()

    try:

        result = subprocess.run(
            command
        )

    except Exception as exc:

        print()
        print(
            f"ERROR running detector: {exc}"
        )

        return False

    if result.returncode != 0:

        print()
        print(
            "ERROR:"
        )

        print(
            "Real-time detector returned "
            f"exit code {result.returncode}."
        )

        return False

    print()
    print(
        "Machine-learning detection completed."
    )
    write_pipeline_status(system="RUNNING", capture="COMPLETED", flow_extraction="COMPLETED", ml_detection="COMPLETED", last_flow=str(flow_file), last_detection=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    return True


# ============================================================================
# CLEANUP OLD FILES
# ============================================================================

def cleanup_old_pcaps(max_files: int = 50):
    """
    Prevent unlimited PCAP accumulation.
    """

    files = sorted(
        CAPTURE_DIR.glob("*.pcap"),
        key=lambda p: p.stat().st_mtime,
        reverse=True
    )

    for old_file in files[max_files:]:

        try:
            old_file.unlink()

            print(
                f"Removed old PCAP: {old_file.name}"
            )

        except OSError:
            pass


# ============================================================================
# SINGLE CYCLE
# ============================================================================

def run_cycle(
    interface: str,
    duration: int,
    tshark_command: str,
    cfm_command: str
):
    """
    Execute one complete real-time detection cycle.
    """

    # ------------------------------------------------------------------------
    # 1. Capture
    # ------------------------------------------------------------------------

    write_pipeline_status(system="RUNNING", capture="RUNNING", flow_extraction="WAITING", ml_detection="WAITING")

    pcap_file = capture_traffic(
        interface=interface,
        duration=duration,
        tshark_command=tshark_command
    )

    if pcap_file is None:
        return False

    # ------------------------------------------------------------------------
    # 2. Convert PCAP to flow features
    # ------------------------------------------------------------------------

    flow_file = run_cicflowmeter(
        pcap_file=pcap_file,
        flow_dir=FLOW_DIR,
        cfm_command=cfm_command
    )

    if flow_file is None:
        return False

    # ------------------------------------------------------------------------
    # 3. Run ML detection
    # ------------------------------------------------------------------------

    success = run_detector(
        flow_file
    )

    # ------------------------------------------------------------------------
    # 4. Cleanup
    # ------------------------------------------------------------------------

    cleanup_old_pcaps()

    return success


# ============================================================================
# CONTINUOUS MONITOR
# ============================================================================

def continuous_monitor(
    interface: str,
    duration: int,
    tshark_command: str,
    cfm_command: str,
    interval: int
):
    """
    Continuously capture and analyse network traffic.
    """

    print_header(
        "CONTINUOUS REAL-TIME DETECTION"
    )

    print(
        "The system will continuously perform:"
    )

    print()
    print(
        "  tshark"
    )

    print(
        "     ↓"
    )

    print(
        "  PCAP"
    )

    print(
        "     ↓"
    )

    print(
        "  CICFlowMeter"
    )

    print(
        "     ↓"
    )

    print(
        "  Flow CSV"
    )

    print(
        "     ↓"
    )

    print(
        "  Random Forest ML pipeline"
    )

    print(
        "     ↓"
    )

    print(
        "  NORMAL / ATTACK"
    )

    print()
    print(
        "Press CTRL+C to stop."
    )

    cycle_number = 0

    try:

        while True:

            cycle_number += 1

            print()
            print(
                "#" * 78
            )

            print(
                f"REAL-TIME DETECTION CYCLE #{cycle_number}"
            )

            print(
                "#" * 78
            )

            start_time = time.time()

            success = run_cycle(
                interface=interface,
                duration=duration,
                tshark_command=tshark_command,
                cfm_command=cfm_command
            )

            elapsed = (
                time.time()
                - start_time
            )

            print()
            print(
                "=" * 78
            )

            if success:
                write_pipeline_status(system="RUNNING", capture="WAITING", flow_extraction="WAITING", ml_detection="WAITING", cycle=cycle_number, last_detection=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

                print(
                    f"Cycle #{cycle_number} completed successfully."
                )

            else:
                write_pipeline_status(system="ERROR", capture="ERROR", flow_extraction="ERROR", ml_detection="ERROR", cycle=cycle_number, last_error="Cycle failed")

                print(
                    f"Cycle #{cycle_number} completed with errors."
                )

            print(
                f"Cycle processing time: {elapsed:.2f} seconds"
            )

            print(
                "=" * 78
            )

            print()

            if interval > 0:

                print(
                    f"Waiting {interval} seconds "
                    "before next cycle..."
                )

                time.sleep(interval)

    except KeyboardInterrupt:

        print()
        print_header(
            "REAL-TIME PIPELINE STOPPED"
        )

        print(
            "User interrupted the monitoring process."
        )


# ============================================================================
# ARGUMENT PARSER
# ============================================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "Real-time web application traffic "
            "attack detection pipeline."
        )
    )

    parser.add_argument(
        "--interface",
        default=DEFAULT_INTERFACE,
        help=(
            "Wireshark/tshark interface number. "
            f"Default: {DEFAULT_INTERFACE}"
        )
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=DEFAULT_CAPTURE_DURATION,
        help=(
            "Capture duration in seconds. "
            f"Default: {DEFAULT_CAPTURE_DURATION}"
        )
    )

    parser.add_argument(
        "--interval",
        type=int,
        default=DEFAULT_POLL_INTERVAL,
        help=(
            "Waiting time between capture cycles. "
            f"Default: {DEFAULT_POLL_INTERVAL}"
        )
    )

    parser.add_argument(
        "--tshark",
        default=DEFAULT_TSHARK,
        help=(
            "Path or command for tshark."
        )
    )

    parser.add_argument(
        "--cfm",
        default=DEFAULT_CFM_COMMAND,
        help=(
            "Path or command for CICFlowMeter cfm.bat."
        )
    )

    parser.add_argument(
        "--once",
        action="store_true",
        help=(
            "Run one capture → flow → detection "
            "cycle and stop."
        )
    )

    return parser.parse_args()


# ============================================================================
# MAIN
# ============================================================================

def main():

    args = parse_arguments()

    print_project_header()

    # ------------------------------------------------------------------------
    # Directory setup
    # ------------------------------------------------------------------------

    create_directories()
    write_pipeline_status(system="STARTING", capture="STARTING", flow_extraction="STARTING", ml_detection="STARTING")

    # ------------------------------------------------------------------------
    # Validate model
    # ------------------------------------------------------------------------

    if not check_model():

        sys.exit(1)

    # ------------------------------------------------------------------------
    # Validate tshark
    # ------------------------------------------------------------------------

    if not check_command(
        args.tshark,
        "Wireshark/tshark"
    ):

        print()
        print(
            "Make sure Wireshark is installed and "
            "tshark is available in PATH."
        )

        sys.exit(1)

    # ------------------------------------------------------------------------
    # CICFlowMeter
    # ------------------------------------------------------------------------

    print()
    print(
        "CICFlowMeter command:"
    )

    print(
        f"  {args.cfm}"
    )

    # ------------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------------

    print()
    print_header(
        "LIVE PIPELINE CONFIGURATION"
    )

    print(
        f"Network interface : {args.interface}"
    )

    print(
        f"Capture duration  : {args.duration} seconds"
    )

    print(
        f"Cycle interval    : {args.interval} seconds"
    )

    print(
        f"tshark            : {args.tshark}"
    )

    print(
        f"CICFlowMeter      : {args.cfm}"
    )

    print(
        f"Capture directory : {CAPTURE_DIR}"
    )

    print(
        f"Flow directory    : {FLOW_DIR}"
    )

    print(
        f"Results directory : {RESULT_DIR}"
    )

    print(
        f"ML pipeline       : {MODEL_FILE}"
    )

    # ------------------------------------------------------------------------
    # Single cycle
    # ------------------------------------------------------------------------

    if args.once:

        print()
        print_header(
            "RUNNING ONE REAL-TIME DETECTION CYCLE"
        )

        success = run_cycle(
            interface=args.interface,
            duration=args.duration,
            tshark_command=args.tshark,
            cfm_command=args.cfm
        )

        if success:

            print()
            print_header(
                "SINGLE REAL-TIME CYCLE COMPLETED"
            )

            sys.exit(0)

        else:

            print()
            print_header(
                "SINGLE REAL-TIME CYCLE FAILED"
            )

            sys.exit(1)

    # ------------------------------------------------------------------------
    # Continuous mode
    # ------------------------------------------------------------------------

    continuous_monitor(
        interface=args.interface,
        duration=args.duration,
        tshark_command=args.tshark,
        cfm_command=args.cfm,
        interval=args.interval
    )


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()
    