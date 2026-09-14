"""
REAL-TIME WEB APPLICATION TRAFFIC ANOMALY DETECTOR

Master's Project:
ANOMALY DETECTION IN WEB APPLICATION TRAFFIC FOR REAL-TIME CYBERATTACK DETECTION

Pipeline:
Network Traffic -> TShark -> PCAP -> CICFlowMeter -> Flow CSV -> ML Model
-> Persistent Detection History -> Alert Management
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    from detection_database import DetectionDatabase
    from alert_manager import AlertManager
except ImportError:
    from .detection_database import DetectionDatabase
    from .alert_manager import AlertManager

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "web_attack_detection_pipeline.joblib"
THRESHOLD_PATH = PROJECT_ROOT / "models" / "detection_threshold.json"
FLOWS_DIR = PROJECT_ROOT / "flows"
RESULTS_DIR = PROJECT_ROOT / "results"
CAPTURES_DIR = PROJECT_ROOT / "captures"
CICFLOWMETER_DIR = PROJECT_ROOT / "CICFlowMeter"

DEFAULT_INTERFACE = "5"
CAPTURE_DURATION = 20
MONITOR_INTERVAL = 1

MODEL_FEATURES = [
    "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Fwd Packet Length Max",
    "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean",
    "Bwd Packet Length Std", "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean",
    "Flow IAT Std", "Flow IAT Max", "Flow IAT Min", "Fwd IAT Total", "Fwd IAT Mean",
    "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min", "Bwd IAT Total", "Bwd IAT Mean",
    "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min", "Fwd PSH Flags", "Bwd PSH Flags",
    "Fwd URG Flags", "Bwd URG Flags", "Fwd Header Length", "Bwd Header Length",
    "Fwd Packets/s", "Bwd Packets/s", "Min Packet Length", "Max Packet Length",
    "Packet Length Mean", "Packet Length Std", "Packet Length Variance", "FIN Flag Count",
    "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count", "URG Flag Count",
    "CWE Flag Count", "ECE Flag Count", "Down/Up Ratio", "Average Packet Size",
    "Avg Fwd Segment Size", "Avg Bwd Segment Size", "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate", "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate", "Subflow Fwd Packets", "Subflow Fwd Bytes", "Subflow Bwd Packets",
    "Subflow Bwd Bytes", "Init_Win_bytes_forward", "Init_Win_bytes_backward",
    "act_data_pkt_fwd", "min_seg_size_forward", "Active Mean", "Active Std", "Active Max",
    "Active Min", "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]

if len(MODEL_FEATURES) != 77:
    raise RuntimeError(f"MODEL_FEATURES contains {len(MODEL_FEATURES)} features; expected 77.")

LIVE_TO_MODEL = {
    "Dst Port": "Destination Port",
    "Total Fwd Packet": "Total Fwd Packets",
    "Total Bwd packets": "Total Backward Packets",
    "Total Length of Fwd Packet": "Total Length of Fwd Packets",
    "Total Length of Bwd Packet": "Total Length of Bwd Packets",
    "Packet Length Min": "Min Packet Length",
    "Packet Length Max": "Max Packet Length",
    "Fwd Segment Size Avg": "Avg Fwd Segment Size",
    "Bwd Segment Size Avg": "Avg Bwd Segment Size",
    "Fwd Bytes/Bulk Avg": "Fwd Avg Bytes/Bulk",
    "Fwd Packet/Bulk Avg": "Fwd Avg Packets/Bulk",
    "Fwd Bulk Rate Avg": "Fwd Avg Bulk Rate",
    "Bwd Bytes/Bulk Avg": "Bwd Avg Bytes/Bulk",
    "Bwd Packet/Bulk Avg": "Bwd Avg Packets/Bulk",
    "Bwd Bulk Rate Avg": "Bwd Avg Bulk Rate",
    "FWD Init Win Bytes": "Init_Win_bytes_forward",
    "Bwd Init Win Bytes": "Init_Win_bytes_backward",
    "Fwd Act Data Pkts": "act_data_pkt_fwd",
    "Fwd Seg Size Min": "min_seg_size_forward",
    "CWR Flag Count": "CWE Flag Count",
}


def print_header() -> None:
    print("\n" + "=" * 70)
    print("REAL-TIME WEB TRAFFIC ANOMALY DETECTOR")
    print("=" * 70)
    print(f"Model: {MODEL_PATH}")


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found:\n{MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    try:
        expected = model.named_steps["preprocessing"].n_features_in_
    except Exception:
        expected = "Unknown"
    try:
        classes = model.named_steps["classifier"].classes_
    except Exception:
        classes = "Unknown"
    print(f"Expected input features: {expected}")
    print(f"Classifier classes: {classes}")
    return model


def load_detection_threshold() -> float:
    if not THRESHOLD_PATH.exists():
        print("\nWARNING: detection_threshold.json not found. Using threshold: 0.50")
        return 0.50
    metadata = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    if "threshold" not in metadata:
        raise ValueError("detection_threshold.json does not contain a threshold value.")
    threshold = float(metadata["threshold"])
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"Invalid detection threshold: {threshold}")
    print(f"\nDetection threshold: {threshold:.2f}")
    print(f"Threshold selection metric: {metadata.get('selection_metric', 'Unknown')}")
    return threshold


def find_cicflowmeter():
    for name in ("cfm.bat", "CICFlowMeter.bat"):
        if CICFLOWMETER_DIR.exists():
            matches = list(CICFLOWMETER_DIR.rglob(name))
            if matches:
                return matches[0]
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def find_tshark():
    found = shutil.which("tshark")
    if found:
        return Path(found)
    for base in (Path(r"C:\Program Files\Wireshark"), Path(r"C:\Program Files (x86)\Wireshark")):
        candidate = base / "tshark.exe"
        if candidate.exists():
            return candidate
    return None


def get_latest_flow_file():
    files = list(FLOWS_DIR.glob("*_Flow.csv"))
    return max(files, key=lambda f: f.stat().st_mtime) if files else None


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()
    df.rename(columns=LIVE_TO_MODEL, inplace=True)
    drop = ["Flow ID", "Src IP", "Dst IP", "Src Port", "Protocol", "Timestamp", "Label"]
    df.drop(columns=[c for c in drop if c in df.columns], inplace=True, errors="ignore")
    missing = [f for f in MODEL_FEATURES if f not in df.columns]
    if missing:
        raise ValueError("Missing model features:\n" + "\n".join(f"  - {f}" for f in missing))
    X = df[MODEL_FEATURES].copy()
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    return X


def _value(row, name, default=None):
    value = row.get(name, default)
    if pd.isna(value):
        return default
    return value


def _detection_record(row, detection_time: str, threshold: float, flow_file: Path) -> dict:
    return {
        "detection_time": detection_time,
        "flow_timestamp": _value(row, "Timestamp"),
        "src_ip": _value(row, "Src IP"),
        "src_port": _value(row, "Src Port"),
        "dst_ip": _value(row, "Dst IP"),
        "dst_port": _value(row, "Dst Port"),
        "protocol": _value(row, "Protocol"),
        "prediction": int(row["Prediction"]),
        "detection": str(row["Detection"]),
        "attack_probability": float(row["Attack Probability"]),
        "detection_threshold": float(threshold),
        "source_flow_file": flow_file.name,
    }


def persist_results(results: pd.DataFrame, threshold: float, flow_file: Path,
                    database: DetectionDatabase, alerts: AlertManager) -> tuple[int, int]:
    detection_count = 0
    alert_count = 0
    for _, row in results.iterrows():
        record = _detection_record(row, str(row["Detection Time"]), threshold, flow_file)
        alert_id = alerts.process_detection(record)
        database.insert_detection(record, alert_id=alert_id)
        detection_count += 1
        if alert_id is not None:
            alert_count += 1
    return detection_count, alert_count


def predict_file(flow_file, model, detection_threshold, save_result=True,
                 database=None, alert_manager=None):
    flow_file = Path(flow_file)
    if not flow_file.exists():
        raise FileNotFoundError(f"Flow CSV not found:\n{flow_file}")
    print("\n" + "=" * 70)
    print("PROCESSING FLOW FILE")
    print("=" * 70)
    print(f"Flow file: {flow_file}")

    df = pd.read_csv(flow_file)
    print(f"Rows received: {len(df)}")
    print(f"Columns received: {len(df.columns)}")
    if df.empty:
        print("No flows found in this CSV.")
        return None

    X = prepare_features(df)
    print(f"Features supplied to model: {X.shape[1]}")

    probabilities = model.predict_proba(X)
    classes = list(model.named_steps["classifier"].classes_)
    if 1 not in classes:
        raise ValueError("Model does not contain class 1 (ATTACK).")
    attack_probability = probabilities[:, classes.index(1)]
    predictions = (attack_probability >= detection_threshold).astype(int)

    result_columns = [c for c in ["Timestamp", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol"] if c in df.columns]
    results = df[result_columns].copy() if result_columns else pd.DataFrame(index=df.index)
    results["Prediction"] = predictions
    results["Detection"] = np.where(predictions == 1, "ATTACK", "NORMAL")
    results["Attack Probability"] = attack_probability
    results["Detection Threshold"] = detection_threshold
    results["Detection Time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results["Source Flow File"] = flow_file.name

    print("\n" + "=" * 70)
    print("DETECTION RESULTS")
    print("=" * 70)
    for index, row in results.iterrows():
        print(f"\nFlow {index + 1}")
        if "Src IP" in row.index:
            src = _value(row, "Src IP", "Unknown")
            port = _value(row, "Src Port")
            print(f"Source      : {src}:{port}" if port is not None else f"Source      : {src}")
        if "Dst IP" in row.index:
            dst = _value(row, "Dst IP", "Unknown")
            port = _value(row, "Dst Port")
            print(f"Destination : {dst}:{port}" if port is not None else f"Destination : {dst}")
        print(f"Prediction  : {int(row['Prediction'])}")
        print(f"Detection   : {row['Detection']}")
        print(f"Attack Prob.: {float(row['Attack Probability']):.4f}")
        print(f"Threshold   : {detection_threshold:.2f}")
        if row["Detection"] == "ATTACK":
            print("!!! ALERT: POTENTIAL CYBERATTACK DETECTED !!!")

    total = len(results)
    attacks = int((results["Prediction"] == 1).sum())
    normal = int((results["Prediction"] == 0).sum())
    rate = attacks / total * 100 if total else 0.0
    print("\n" + "=" * 70)
    print("DETECTION SUMMARY")
    print("=" * 70)
    print(f"Total flows     : {total}")
    print(f"Normal flows    : {normal}")
    print(f"Attack flows    : {attacks}")
    print(f"Attack rate     : {rate:.2f}%")
    print(f"Threshold       : {detection_threshold:.2f}")
    print("Threshold metric: F1")

    database = database or DetectionDatabase()
    alert_manager = alert_manager or AlertManager(database)
    persisted, new_alerts = persist_results(results, detection_threshold, flow_file, database, alert_manager)
    print(f"Persistent history records added: {persisted}")
    print(f"New/correlated attack alerts: {new_alerts}")
    print(f"Detection database: {database.db_path}")

    if save_result:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        output_file = RESULTS_DIR / "realtime_detection_results.csv"
        results.to_csv(output_file, index=False)
        print(f"Results saved to: {output_file}")
    return results


def convert_pcap_to_flow(pcap_file, cicflowmeter):
    pcap_file = Path(pcap_file)
    FLOWS_DIR.mkdir(parents=True, exist_ok=True)
    expected = FLOWS_DIR / f"{pcap_file.name}_Flow.csv"
    if expected.exists():
        try:
            expected.unlink()
        except OSError:
            pass
    command = [str(cicflowmeter), str(pcap_file), str(FLOWS_DIR)]
    print("\n" + "-" * 70)
    print("CICFLOWMETER FLOW EXTRACTION")
    print("-" * 70)
    print(f"PCAP input : {pcap_file}")
    print(f"Flow output: {FLOWS_DIR}")
    try:
        process = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace", shell=False)
    except Exception as exc:
        print(f"CICFlowMeter execution failed: {exc}")
        return None
    if process.stdout:
        print(process.stdout)
    if process.returncode != 0:
        print(f"CICFlowMeter returned error code: {process.returncode}")
        return None
    for _ in range(20):
        if expected.exists() and expected.stat().st_size > 0:
            print(f"CICFlowMeter completed successfully. Flow CSV: {expected}")
            return expected
        time.sleep(0.5)
    candidates = [f for f in FLOWS_DIR.glob("*_Flow.csv") if f.exists()]
    if candidates:
        latest = max(candidates, key=lambda f: f.stat().st_mtime)
        if time.time() - latest.stat().st_mtime < 60:
            print(f"Flow CSV detected: {latest}")
            return latest
    print("CICFlowMeter did not produce a Flow CSV.")
    return None


def capture_network_traffic(tshark, interface, duration, output_file):
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_file.with_suffix(".part.pcap")
    if temporary.exists():
        try:
            temporary.unlink()
        except OSError:
            pass
    command = [str(tshark), "-i", str(interface), "-a", f"duration:{duration}", "-w", str(temporary)]
    print("\n" + "-" * 70)
    print("NETWORK CAPTURE")
    print("-" * 70)
    print(f"Interface : {interface}")
    print(f"Duration  : {duration} seconds")
    print(f"PCAP      : {output_file.name}")
    try:
        process = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 text=True, encoding="utf-8", errors="replace", shell=False)
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        print(f"TShark execution failed: {exc}")
        return False
    if process.returncode != 0:
        print("TShark returned an error.")
        if process.stderr:
            print(process.stderr)
        return False
    if temporary.exists():
        try:
            if output_file.exists():
                output_file.unlink()
            temporary.rename(output_file)
        except Exception as exc:
            print(f"Could not finalize capture file: {exc}")
            return False
    if not output_file.exists():
        print("TShark completed but no PCAP file was created.")
        return False
    print(f"Capture completed: {output_file.stat().st_size:,} bytes")
    return True


def live_mode(model, threshold, interface=DEFAULT_INTERFACE, duration=CAPTURE_DURATION):
    print("\n" + "=" * 70)
    print("MODE 4: AUTOMATIC LIVE MONITORING")
    print("=" * 70)
    print("Network traffic -> TShark -> PCAP -> CICFlowMeter -> Flow CSV -> ML detection -> history/alerts")
    tshark = find_tshark()
    if tshark is None:
        raise FileNotFoundError("TShark was not found. Make sure Wireshark is installed.")
    cicflowmeter = find_cicflowmeter()
    if cicflowmeter is None:
        raise FileNotFoundError(f"CICFlowMeter launcher not found inside {CICFLOWMETER_DIR}")

    db = DetectionDatabase()
    alerts = AlertManager(db)
    for directory in (CAPTURES_DIR, FLOWS_DIR, RESULTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    print(f"TShark: {tshark}")
    print(f"CICFlowMeter: {cicflowmeter}")
    print(f"Detection database: {db.db_path}")
    print(f"Interface: {interface} | Capture window: {duration}s")
    print("LIVE MONITOR IS ACTIVE - press CTRL+C to stop.")

    capture_number = 0
    try:
        while True:
            capture_number += 1
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            pcap = CAPTURES_DIR / f"live_{timestamp}.pcap"
            print(f"\n{'=' * 70}\nLIVE CAPTURE #{capture_number}\n{'=' * 70}")
            if not capture_network_traffic(tshark, interface, duration, pcap):
                time.sleep(MONITOR_INTERVAL)
                continue
            flow = convert_pcap_to_flow(pcap, cicflowmeter)
            if flow is None:
                continue
            try:
                predict_file(flow, model, threshold, save_result=True, database=db, alert_manager=alerts)
            except Exception as exc:
                print(f"LIVE DETECTION ERROR: {exc}")
            print("\nLIVE MONITORING CONTINUES")
            time.sleep(MONITOR_INTERVAL)
    except KeyboardInterrupt:
        print(f"\n\n{'=' * 70}\nLIVE MONITORING STOPPED\n{'=' * 70}")
        print(f"Capture windows processed: {capture_number}")
        print(f"Persistent summary: {db.summary()}")


def newest_mode(model, threshold):
    flow = get_latest_flow_file()
    if flow is None:
        raise FileNotFoundError(f"No Flow CSV files found in:\n{FLOWS_DIR}")
    print(f"\nAutomatically selected newest flow file:\n{flow}")
    predict_file(flow, model, threshold)


def all_files_mode(model, threshold):
    flow_files = sorted(
        FLOWS_DIR.glob("*_Flow.csv"),
        key=lambda f: f.stat().st_mtime
    )

    if not flow_files:
        raise FileNotFoundError(
            f"No Flow CSV files found in:\n{FLOWS_DIR}"
        )

    db = DetectionDatabase()
    alerts = AlertManager(db)

    all_results = []

    successful = 0
    failed = 0
    skipped = 0

    total_flows = 0
    total_attacks = 0
    total_normal = 0

    print("\n" + "=" * 70)
    print("DUPLICATE-SAFE BATCH DETECTION")
    print("=" * 70)
    print(f"Flow files discovered: {len(flow_files)}")
    print(f"Database: {db.db_path}")

    for number, flow in enumerate(flow_files, 1):

        print(
            f"\n{'#' * 70}\n"
            f"FILE {number} OF {len(flow_files)}\n"
            f"{flow.name}\n"
            f"{'#' * 70}"
        )

        # ---------------------------------------------------------
        # DUPLICATE CHECK
        # ---------------------------------------------------------
        if db.is_file_processed(flow.name):
            print("STATUS: ALREADY PROCESSED")
            print("ACTION: SKIPPING")
            skipped += 1
            continue

        try:
            results = predict_file(
                flow,
                model,
                threshold,
                save_result=False,
                database=db,
                alert_manager=alerts,
            )

            if results is None:
                print("STATUS: NO RESULTS")
                continue

            all_results.append(results)

            file_flow_count = len(results)
            file_attack_count = int(
                (results["Prediction"] == 1).sum()
            )
            file_normal_count = int(
                (results["Prediction"] == 0).sum()
            )

            # -----------------------------------------------------
            # MARK FILE AS PROCESSED ONLY AFTER SUCCESSFUL DETECTION
            # -----------------------------------------------------
            marked = db.mark_file_processed(
                flow.name,
                detection_count=file_flow_count,
                attack_count=file_attack_count,
            )

            if not marked:
                print(
                    "WARNING: File could not be marked as newly processed."
                )

            total_flows += file_flow_count
            total_attacks += file_attack_count
            total_normal += file_normal_count

            successful += 1

            print(
                f"\nFILE COMPLETE: "
                f"{file_flow_count} flows | "
                f"{file_attack_count} attacks | "
                f"{file_normal_count} normal"
            )

        except Exception as exc:
            failed += 1

            print(
                f"FAILED: {flow.name}\n"
                f"{exc}"
            )

    # -------------------------------------------------------------
    # SAVE RESULTS FROM THIS RUN
    # -------------------------------------------------------------
    if all_results:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        batch_output = (
            RESULTS_DIR /
            "all_realtime_detection_results.csv"
        )

        pd.concat(
            all_results,
            ignore_index=True
        ).to_csv(
            batch_output,
            index=False
        )

        print(
            f"\nBatch results saved to:\n"
            f"{batch_output}"
        )

    rate = (
        total_attacks / total_flows * 100
        if total_flows
        else 0.0
    )

    # -------------------------------------------------------------
    # FINAL SUMMARY
    # -------------------------------------------------------------
    print("\n" + "=" * 70)
    print("BATCH DETECTION SUMMARY")
    print("=" * 70)

    print(f"Flow files found       : {len(flow_files)}")
    print(f"New files processed    : {successful}")
    print(f"Already processed      : {skipped}")
    print(f"Failed                 : {failed}")

    print(f"New flows processed    : {total_flows}")
    print(f"Normal flows           : {total_normal}")
    print(f"Attack flows           : {total_attacks}")
    print(f"Attack rate            : {rate:.2f}%")

    print("\nPersistent database:")
    print(db.summary())

    print("\nProcessed-file registry:")
    print(db.processed_files_summary())

def single_file_mode(flow_file, model, threshold):
    predict_file(flow_file, model, threshold)


def main():
    print_header()
    model = load_model()
    threshold = load_detection_threshold()
    if "--live" in sys.argv:
        interface, duration = DEFAULT_INTERFACE, CAPTURE_DURATION
        if "--interface" in sys.argv:
            i = sys.argv.index("--interface")
            interface = sys.argv[i + 1]
        if "--duration" in sys.argv:
            i = sys.argv.index("--duration")
            duration = int(sys.argv[i + 1])
            if duration <= 0:
                raise ValueError("Capture duration must be greater than 0.")
        live_mode(model, threshold, interface, duration)
        return
    if "--all" in sys.argv:
        all_files_mode(model, threshold)
        return
    if len(sys.argv) > 1:
        argument = sys.argv[1]
        if argument.startswith("--"):
            raise ValueError(f"Unknown option: {argument}")
        single_file_mode(argument, model, threshold)
        return
    newest_mode(model, threshold)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nProgram stopped by user.")
        sys.exit(0)
    except Exception as exc:
        print("\n" + "=" * 70)
        print("DETECTION ERROR")
        print("=" * 70)
        print(exc)
        sys.exit(1)