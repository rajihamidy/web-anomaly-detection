r"""
TrustLab Real-Time Web Traffic Anomaly Detector
================================================
Usage:
    python .\realtime\trustlab_realtime_detector.py --file ".\flows\your_file_Flow.csv"
    python .\realtime\trustlab_realtime_detector.py --all

Uses the existing TrustLab model, 70-feature schema, threshold file,
SQLite detection history, and CSV output.
"""

import argparse
import json
import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "trustlab_rf_independent_pipeline.joblib"
SCHEMA_PATH = PROJECT_ROOT / "models" / "trustlab_rf_independent_schema.json"
THRESHOLD_PATH = PROJECT_ROOT / "models" / "trustlab_rf_independent_threshold.json"

RESULTS_DIR = PROJECT_ROOT / "results"
FLOWS_DIR = PROJECT_ROOT / "flows"

DATABASE_PATH = RESULTS_DIR / "detection_history.db"
RESULTS_CSV = RESULTS_DIR / "trustlab_realtime_results.csv"
ALL_RESULTS_CSV = RESULTS_DIR / "all_trustlab_realtime_results.csv"

TABLE_NAME = "trustlab_detections"


# ============================================================
# CICFLOWMETER HEADER ALIASES
# Model feature name -> common CICFlowMeter CSV header
# ============================================================

ALIASES = {
    "Flow Duration": "Flow Duration",
    "Tot Fwd Pkts": "Total Fwd Packet",
    "Tot Bwd Pkts": "Total Bwd packets",
    "TotLen Fwd Pkts": "Total Length of Fwd Packet",
    "TotLen Bwd Pkts": "Total Length of Bwd Packet",
    "Fwd Pkt Len Max": "Fwd Packet Length Max",
    "Fwd Pkt Len Min": "Fwd Packet Length Min",
    "Fwd Pkt Len Mean": "Fwd Packet Length Mean",
    "Fwd Pkt Len Std": "Fwd Packet Length Std",
    "Bwd Pkt Len Max": "Bwd Packet Length Max",
    "Bwd Pkt Len Min": "Bwd Packet Length Min",
    "Bwd Pkt Len Mean": "Bwd Packet Length Mean",
    "Bwd Pkt Len Std": "Bwd Packet Length Std",
    "Flow Byts/s": "Flow Bytes/s",
    "Flow Pkts/s": "Flow Packets/s",
    "Fwd IAT Tot": "Fwd IAT Total",
    "Bwd IAT Tot": "Bwd IAT Total",
    "Fwd Header Len": "Fwd Header Length",
    "Bwd Header Len": "Bwd Header Length",
    "Fwd Pkts/s": "Fwd Packets/s",
    "Bwd Pkts/s": "Bwd Packets/s",
    "Pkt Len Min": "Packet Length Min",
    "Pkt Len Max": "Packet Length Max",
    "Pkt Len Mean": "Packet Length Mean",
    "Pkt Len Std": "Packet Length Std",
    "Pkt Len Var": "Packet Length Variance",
    "FIN Flag Cnt": "FIN Flag Count",
    "SYN Flag Cnt": "SYN Flag Count",
    "RST Flag Cnt": "RST Flag Count",
    "PSH Flag Cnt": "PSH Flag Count",
    "ACK Flag Cnt": "ACK Flag Count",
    "URG Flag Cnt": "URG Flag Count",
    "CWE Flag Count": "CWE Flag Count",
    "ECE Flag Cnt": "ECE Flag Count",
    "Pkt Size Avg": "Average Packet Size",
    "Fwd Seg Size Avg": "Avg Fwd Segment Size",
    "Bwd Seg Size Avg": "Avg Bwd Segment Size",
    "Fwd Byts/b Avg": "Fwd Bytes/Bulk Avg",
    "Fwd Pkts/b Avg": "Fwd Packet/Bulk Avg",
    "Fwd Blk Rate Avg": "Fwd Bulk Rate Avg",
    "Bwd Byts/b Avg": "Bwd Bytes/Bulk Avg",
    "Bwd Pkts/b Avg": "Bwd Packet/Bulk Avg",
    "Bwd Blk Rate Avg": "Bwd Bulk Rate Avg",
    "Subflow Fwd Pkts": "Subflow Fwd Packets",
    "Subflow Fwd Byts": "Subflow Fwd Bytes",
    "Subflow Bwd Pkts": "Subflow Bwd Packets",
    "Subflow Bwd Byts": "Subflow Bwd Bytes",
    "Init Fwd Win Byts": "FWD Init Win Bytes",
    "Init Bwd Win Byts": "Bwd Init Win Bytes",
    "Fwd Act Data Pkts": "act_data_pkt_fwd",
    "Fwd Seg Size Min": "min_seg_size_forward",
}


# ============================================================
# GENERAL UTILITIES
# ============================================================

def current_timestamp():
    return datetime.now().isoformat(timespec="seconds")


def ensure_results_directory():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FLOWS_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def normalize_feature_name(name):
    text = str(name).strip().lower()

    replacements = [
        (r"\btotlen\b", "total length"),
        (r"\btot\b", "total"),
        (r"\bfwd\b", "forward"),
        (r"\bbwd\b", "backward"),
        (r"\bpkts\b", "packets"),
        (r"\bpkt\b", "packet"),
        (r"\bbyts\b", "bytes"),
        (r"\bcnt\b", "count"),
        (r"\bavg\b", "average"),
        (r"\bvar\b", "variance"),
        (r"\bstd\b", "std"),
        (r"\binit\b", "initial"),
        (r"\bwin\b", "window"),
        (r"\bseg\b", "segment"),
        (r"\bact_data_pkt_fwd\b", "active data packet forward"),
        (r"\bmin_seg_size_forward\b", "minimum segment size forward"),
        (r"\bfwd bytes/bulk avg\b", "forward bytes bulk average"),
        (r"\bbwd bytes/bulk avg\b", "backward bytes bulk average"),
        (r"\bfwd packet/bulk avg\b", "forward packet bulk average"),
        (r"\bbwd packet/bulk avg\b", "backward packet bulk average"),
        (r"\bfwd bulk rate avg\b", "forward bulk rate average"),
        (r"\bbwd bulk rate avg\b", "backward bulk rate average"),
        (r"\bfwd packets/s\b", "forward packets per second"),
        (r"\bbwd packets/s\b", "backward packets per second"),
        (r"\bflow bytes/s\b", "flow bytes per second"),
        (r"\bflow packets/s\b", "flow packets per second"),
    ]

    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text)

    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def safe_value(row, names, default=None):
    """Return the first available, non-null value from a pandas row."""
    for name in names:
        if name in row.index:
            value = row[name]

            if value is None:
                continue

            try:
                if pd.isna(value):
                    continue
            except (TypeError, ValueError):
                pass

            return value

    return default


def to_optional_int(value):
    """Convert pandas/numpy numeric values into native Python integers."""
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None

        return int(float(value))

    except (TypeError, ValueError, OverflowError):
        return None


def to_sqlite_value(value):
    """
    Convert pandas/numpy values to SQLite-compatible native Python values.
    This prevents numpy integer protocol values from being stored as BLOBs.
    """
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")

    if isinstance(value, (bool, np.bool_)):
        return int(value)

    if isinstance(value, (int, float, str)):
        return value

    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()

    return str(value)


def parse_flow_timestamp(value):
    """
    Parse CICFlowMeter timestamps such as:
    25/10/2026 12:36:26 PM

    Return ISO format when parsing succeeds; otherwise preserve the
    original non-empty value rather than inventing a timestamp.
    """
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    text = str(value).strip()

    if not text:
        return None

    formats = [
        "%d/%m/%Y %I:%M:%S %p",
        "%d/%m/%Y %H:%M:%S",
        "%m/%d/%Y %I:%M:%S %p",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
    ]

    for fmt in formats:
        try:
            return datetime.strptime(text, fmt).isoformat(
                timespec="seconds"
            )
        except ValueError:
            continue

    # Preserve unrecognised timestamps for traceability.
    return text


def quote_identifier(identifier):
    """Safely quote a SQLite table or column identifier."""
    return '"' + str(identifier).replace('"', '""') + '"'


# ============================================================
# CONFIGURATION
# ============================================================

def find_threshold(obj):
    keys = (
        "threshold",
        "detection_threshold",
        "optimal_threshold",
        "selected_threshold",
        "best_threshold",
    )

    if isinstance(obj, (int, float)) and 0 <= obj <= 1:
        return float(obj)

    if isinstance(obj, dict):
        for key in keys:
            value = obj.get(key)

            if isinstance(value, (int, float)) and 0 <= value <= 1:
                return float(value)

        for value in obj.values():
            found = find_threshold(value)

            if found is not None:
                return found

    return None


def find_feature_list(obj):
    feature_keys = {
        "features",
        "feature_names",
        "feature_names_in",
        "feature_names_in_",
        "expected_features",
        "selected_features",
        "input_features",
        "model_features",
        "feature_columns",
        "model_input_features",
        "columns",
        "x_columns",
        "x_features",
    }

    if isinstance(obj, list):
        if len(obj) > 1 and all(isinstance(item, str) for item in obj):
            return obj

        return None

    if not isinstance(obj, dict):
        return None

    for key, value in obj.items():
        if str(key).strip().lower() in feature_keys:
            if (
                isinstance(value, list)
                and len(value) > 1
                and all(isinstance(item, str) for item in value)
            ):
                return value

    for value in obj.values():
        found = find_feature_list(value)

        if found is not None:
            return found

    return None


def load_configuration():
    required_files = [MODEL_PATH, SCHEMA_PATH, THRESHOLD_PATH]
    missing = [str(path) for path in required_files if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "Required TrustLab files were not found:\n"
            + "\n".join(missing)
        )

    model = joblib.load(MODEL_PATH)
    schema = load_json(SCHEMA_PATH)
    threshold_data = load_json(THRESHOLD_PATH)

    features = find_feature_list(schema)

    if not features:
        model_features = getattr(model, "feature_names_in_", None)

        if model_features is None and hasattr(model, "named_steps"):
            for step in reversed(list(model.named_steps.values())):
                model_features = getattr(step, "feature_names_in_", None)

                if model_features is not None:
                    break

        if model_features is not None:
            features = [str(item) for item in model_features]

    if not features:
        raise ValueError(
            f"Could not extract model features from {SCHEMA_PATH.name}."
        )

    features = [str(feature).strip() for feature in features]

    if len(features) != len(set(features)):
        raise ValueError("The model schema contains duplicate feature names.")

    if hasattr(model, "n_features_in_"):
        if model.n_features_in_ != len(features):
            raise ValueError(
                f"Model expects {model.n_features_in_} features, "
                f"but schema provides {len(features)}."
            )

    threshold = find_threshold(threshold_data)

    if threshold is None:
        raise ValueError(
            f"Could not read a valid threshold from {THRESHOLD_PATH.name}."
        )

    print(f"Model loaded: {MODEL_PATH.name}")
    print(f"Model features: {len(features)}")
    print(f"Detection threshold: {threshold:.6f}")

    return model, features, threshold


# ============================================================
# FEATURE PREPARATION
# ============================================================

def prepare_features(raw, features):
    """
    Align raw CICFlowMeter columns to the model's ordered feature list.

    Recalculate invalid rate values only when their source data is valid.
    Keep unresolved values as NaN; never invent missing measurements.
    """
    raw = raw.copy()
    raw.columns = raw.columns.astype(str).str.strip()

    header_lookup = {}

    for column in raw.columns:
        key = normalize_feature_name(column)
        header_lookup.setdefault(key, []).append(column)

    selected_columns = {}
    missing_features = []
    ambiguous_features = []

    for feature in features:
        preferred = ALIASES.get(feature, feature)

        if preferred in raw.columns:
            selected_columns[feature] = preferred
            continue

        if feature in raw.columns:
            selected_columns[feature] = feature
            continue

        matches = header_lookup.get(normalize_feature_name(feature), [])

        if len(matches) == 1:
            selected_columns[feature] = matches[0]

        elif len(matches) > 1:
            ambiguous_features.append(f"{feature}: {matches}")

        else:
            missing_features.append(feature)

    errors = []

    if missing_features:
        errors.append(
            "Missing model features: " + ", ".join(missing_features)
        )

    if ambiguous_features:
        errors.append(
            "Ambiguous feature mappings: "
            + "; ".join(ambiguous_features)
        )

    if errors:
        raise ValueError("\n".join(errors))

    X = pd.DataFrame(
        {
            feature: pd.to_numeric(
                raw[selected_columns[feature]], errors="coerce"
            )
            for feature in features
        },
        index=raw.index,
    )

    X = X.replace([np.inf, -np.inf], np.nan)

    # CICFlowMeter records Flow Duration in microseconds.
    if "Flow Duration" in X.columns:
        duration_seconds = X["Flow Duration"] / 1_000_000.0

        valid_duration = (
            np.isfinite(duration_seconds)
            & duration_seconds.gt(0)
        )

        rate_definitions = {
            "Flow Pkts/s": ("Tot Fwd Pkts", "Tot Bwd Pkts"),
            "Flow Byts/s": ("TotLen Fwd Pkts", "TotLen Bwd Pkts"),
        }

        for rate_feature, source_features in rate_definitions.items():
            if rate_feature not in X.columns:
                continue

            forward_feature, backward_feature = source_features

            if (
                forward_feature not in X.columns
                or backward_feature not in X.columns
            ):
                continue

            invalid_rate = ~np.isfinite(X[rate_feature])

            forward = X[forward_feature]
            backward = X[backward_feature]

            valid_totals = np.isfinite(forward) & np.isfinite(backward)

            can_recalculate = (
                invalid_rate & valid_duration & valid_totals
            )

            if can_recalculate.any():
                numerator = forward + backward

                X.loc[can_recalculate, rate_feature] = (
                    numerator.loc[can_recalculate]
                    / duration_seconds.loc[can_recalculate]
                )

                print(
                    f"  RATE REPAIR: {rate_feature}: recalculated "
                    f"{int(can_recalculate.sum())} value(s)."
                )

    X = X.replace([np.inf, -np.inf], np.nan)

    # Informational warnings only: do not fabricate subflow values.
    for feature in features:
        if "subflow" in normalize_feature_name(feature):
            zero_count = int(X[feature].eq(0).sum())

            if zero_count:
                print(
                    f"  DATA QUALITY WARNING: {feature} contains "
                    f"{zero_count}/{len(X)} zero values."
                )

    invalid_counts = X.isna().sum()
    invalid_counts = invalid_counts[invalid_counts > 0]

    if not invalid_counts.empty:
        print("\n  DATA QUALITY: unresolved invalid model inputs:")

        for feature, count in invalid_counts.items():
            print(f"    {feature}: {int(count)} row(s)")

        invalid_rows = X.isna().any(axis=1)

        print(
            f"  DATA QUALITY: {int(invalid_rows.sum())}/{len(X)} "
            "flow row(s) will be excluded from inference."
        )

    return X


# ============================================================
# ATTACK PROBABILITIES
# ============================================================

def get_attack_probabilities(model, X):
    if not hasattr(model, "predict_proba"):
        raise TypeError("The loaded model does not support predict_proba().")

    probabilities = model.predict_proba(X)
    classes = list(getattr(model, "classes_", []))

    if 1 in classes:
        attack_index = classes.index(1)

    elif "1" in classes:
        attack_index = classes.index("1")

    else:
        raise ValueError(
            f"Could not identify attack class 1. Model classes: {classes}"
        )

    return probabilities[:, attack_index]


# ============================================================
# DATABASE INITIALISATION
# ============================================================

def initialise_database():
    """
    Create the table only if it does not exist.

    Existing tables and historical records are preserved. This function
    deliberately does not drop, recreate, or migrate an existing table.
    """
    ensure_results_directory()

    with sqlite3.connect(DATABASE_PATH, timeout=30) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS trustlab_detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                detection_time TEXT,
                source_file TEXT,
                source_flow_file TEXT,
                source_row INTEGER,
                flow_timestamp TEXT,
                src_ip TEXT,
                dst_ip TEXT,
                src_port INTEGER,
                dst_port INTEGER,
                protocol INTEGER,
                prediction TEXT,
                detection TEXT,
                attack_probability REAL,
                probability REAL,
                threshold REAL,
                detection_threshold REAL,
                model_name TEXT
            )
            """
        )
        connection.commit()


def get_table_schema(connection):
    schema = connection.execute(
        f"PRAGMA table_info({quote_identifier(TABLE_NAME)})"
    ).fetchall()

    if not schema:
        raise RuntimeError(
            f"Database table '{TABLE_NAME}' does not exist."
        )

    # Each row: cid, name, type, notnull, default_value, primary_key.
    return [
        {
            "name": row[1],
            "type": (row[2] or "").upper(),
            "notnull": bool(row[3]),
            "default": row[4],
            "pk": bool(row[5]),
        }
        for row in schema
    ]


# ============================================================
# DATABASE INSERTION
# ============================================================

def insert_detection(
    source_file,
    source_row,
    raw_row,
    prediction,
    probability,
    threshold,
):
    """
    Insert one scored flow using the actual existing database column names.

    Correctly maps:
      - Timestamp -> flow_timestamp
      - CSV filename -> source_flow_file / source_file
      - Protocol -> native integer (e.g. 6 = TCP, 17 = UDP)
      - Prediction, probability, threshold, and model name

    Existing history is preserved.
    """
    detection_time = current_timestamp()
    source_file = str(source_file)
    source_row = int(source_row)

    prediction = str(prediction).upper()
    probability = float(probability)
    threshold = float(threshold)

    # Parse the actual CICFlowMeter Timestamp field.
    flow_timestamp = parse_flow_timestamp(
        safe_value(
            raw_row,
            ["Timestamp", "timestamp", "Flow Timestamp", "flow_timestamp"],
        )
    )

    # Convert Protocol to a native Python int, avoiding numpy.int64 -> BLOB.
    protocol = to_optional_int(
        safe_value(raw_row, ["Protocol", "protocol", "Proto", "proto"])
    )

    # Extract endpoint fields.
    src_ip = safe_value(
        raw_row, ["Src IP", "Source IP", "src_ip", "source_ip", "Source"]
    )
    dst_ip = safe_value(
        raw_row, ["Dst IP", "Destination IP", "dst_ip", "destination_ip",
                  "Destination"]
    )

    src_port = to_optional_int(
        safe_value(raw_row, ["Src Port", "Source Port", "src_port"])
    )
    dst_port = to_optional_int(
        safe_value(raw_row, ["Dst Port", "Destination Port", "dst_port"])
    )

    # Canonical values, plus known schema variations.
    record = {
        "detection_time": detection_time,
        "timestamp": detection_time,
        "flow_timestamp": flow_timestamp,

        "source_file": source_file,
        "source_flow_file": source_file,
        "file_name": source_file,
        "filename": source_file,

        "source_row": source_row,
        "row_number": source_row,

        "src_ip": src_ip,
        "source_ip": src_ip,
        "src": src_ip,

        "dst_ip": dst_ip,
        "destination_ip": dst_ip,
        "dst": dst_ip,

        "src_port": src_port,
        "source_port": src_port,

        "dst_port": dst_port,
        "destination_port": dst_port,

        "protocol": protocol,
        "proto": protocol,

        "prediction": prediction,
        "predicted_label": prediction,
        "label": prediction,
        "detection": prediction,

        "attack_probability": probability,
        "attack_prob": probability,
        "probability": probability,

        "threshold": threshold,
        "detection_threshold": threshold,

        "model_name": MODEL_PATH.stem,
        "model": MODEL_PATH.stem,
        "classifier_name": MODEL_PATH.stem,
    }

    with sqlite3.connect(DATABASE_PATH, timeout=30) as connection:
        connection.execute("PRAGMA busy_timeout = 30000")

        schema = get_table_schema(connection)
        columns = {column["name"] for column in schema}

        # Use the actual source-file and row column names for duplicate checks.
        source_column = next(
            (
                name for name in ("source_flow_file", "source_file", "file_name",
                                  "filename")
                if name in columns
            ),
            None,
        )

        row_column = next(
            (
                name for name in ("source_row", "row_number")
                if name in columns
            ),
            None,
        )

        if source_column and row_column:
            duplicate_query = (
                f"SELECT 1 FROM {quote_identifier(TABLE_NAME)} "
                f"WHERE {quote_identifier(source_column)} = ? "
                f"AND {quote_identifier(row_column)} = ? LIMIT 1"
            )

            duplicate = connection.execute(
                duplicate_query,
                (source_file, source_row),
            ).fetchone()

            if duplicate:
                return False

        insert_record = {}

        for column in schema:
            name = column["name"]

            # Let SQLite generate an INTEGER PRIMARY KEY.
            if name == "id" and column["pk"]:
                continue

            if name in record:
                value = record[name]
            else:
                value = None

            # Keep protocol as an integer, even if the old schema declared
            # the column as BLOB. SQLite supports integer values in that field.
            if name in ("protocol", "proto") and value is not None:
                value = int(value)

            value = to_sqlite_value(value)

            if value is not None:
                insert_record[name] = value

        # Validate mandatory columns before executing the INSERT.
        missing_required = []

        for column in schema:
            name = column["name"]

            if name == "id" and column["pk"]:
                continue

            if (
                column["notnull"]
                and column["default"] is None
                and name not in insert_record
            ):
                missing_required.append(name)

        if missing_required:
            raise RuntimeError(
                "Cannot insert detection. Required database columns "
                "have no mapped values: "
                + ", ".join(missing_required)
                + ". Existing database history was not deleted."
            )

        if not insert_record:
            raise RuntimeError(
                f"No matching fields found for table '{TABLE_NAME}'."
            )

        insert_columns = list(insert_record.keys())

        quoted_columns = ", ".join(
            quote_identifier(name) for name in insert_columns
        )
        placeholders = ", ".join("?" for _ in insert_columns)

        sql = (
            f"INSERT INTO {quote_identifier(TABLE_NAME)} "
            f"({quoted_columns}) VALUES ({placeholders})"
        )

        connection.execute(
            sql,
            [insert_record[name] for name in insert_columns],
        )

        connection.commit()

    return True


# ============================================================
# PROCESS ONE FLOW CSV
# ============================================================

def process_flow_file(flow_file, model, features, threshold):
    flow_file = Path(flow_file)

    if not flow_file.is_absolute():
        flow_file = (Path.cwd() / flow_file).resolve()

    if not flow_file.exists():
        raise FileNotFoundError(f"Flow CSV not found: {flow_file}")

    print(f"\nProcessing: {flow_file.name}")

    raw = pd.read_csv(flow_file, low_memory=False)
    raw.columns = raw.columns.astype(str).str.strip()

    if raw.empty:
        print("No flow rows found; skipping file.")
        return pd.DataFrame()

    print(f"Flow rows: {len(raw)}")
    print(f"CSV columns: {len(raw.columns)}")

    X = prepare_features(raw, features)

    # Score only rows with complete, finite numerical inputs.
    valid_mask = X.notna().all(axis=1) & np.isfinite(X).all(axis=1)

    valid_positions = np.flatnonzero(valid_mask.to_numpy())
    invalid_positions = np.flatnonzero(~valid_mask.to_numpy())

    probabilities = np.full(len(raw), np.nan, dtype=float)
    predictions = np.full(
        len(raw), "INVALID_FEATURES", dtype=object
    )

    if len(valid_positions) > 0:
        valid_X = X.iloc[valid_positions]
        valid_probabilities = get_attack_probabilities(model, valid_X)

        valid_predictions = np.where(
            valid_probabilities >= threshold,
            "ATTACK",
            "NORMAL",
        )

        probabilities[valid_positions] = valid_probabilities
        predictions[valid_positions] = valid_predictions

    # Preserve every original flow, including unscored rows.
    results = raw.copy()

    results["Source_File"] = flow_file.name
    results["Source_Row"] = np.arange(len(raw))
    results["Flow_Timestamp"] = (
        raw["Timestamp"].apply(parse_flow_timestamp)
        if "Timestamp" in raw.columns
        else None
    )
    results["Attack_Probability"] = probabilities
    results["Detection_Threshold"] = threshold
    results["Prediction"] = predictions
    results["Detection_Timestamp"] = current_timestamp()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_CSV, index=False)

    inserted = 0
    duplicates = 0

    # Only insert flows that the model actually scored.
    for index in valid_positions:
        was_inserted = insert_detection(
            source_file=flow_file.name,
            source_row=int(index),
            raw_row=raw.iloc[index],
            prediction=str(predictions[index]),
            probability=float(probabilities[index]),
            threshold=threshold,
        )

        if was_inserted is False:
            duplicates += 1
        else:
            inserted += 1

    attack_count = int(np.sum(predictions == "ATTACK"))
    normal_count = int(np.sum(predictions == "NORMAL"))
    invalid_count = len(invalid_positions)

    print("\nDetection summary")
    print("-----------------")
    print(f"Total flows: {len(raw)}")
    print(f"Valid flows scored: {len(valid_positions)}")
    print(f"ATTACK: {attack_count}")
    print(f"NORMAL: {normal_count}")
    print(f"INVALID_FEATURES (not scored): {invalid_count}")

    if len(valid_positions) > 0:
        print(
            "Mean attack probability: "
            f"{np.mean(probabilities[valid_positions]):.6f}"
        )
    else:
        print("Mean attack probability: unavailable (no valid flows)")

    print(f"Threshold: {threshold:.6f}")
    print(f"New database records: {inserted}")
    print(f"Duplicate records skipped: {duplicates}")
    print(f"Results saved: {RESULTS_CSV}")
    print(f"Database: {DATABASE_PATH}")

    if invalid_count:
        print(
            "NOTE: Invalid rows remain in the CSV but were not classified "
            "as ATTACK or NORMAL and were not inserted as detections."
        )

    return results


# ============================================================
# PROCESS ALL FLOW CSV FILES
# ============================================================

def process_all_flow_files(model, features, threshold):
    flow_files = sorted(FLOWS_DIR.glob("*_Flow.csv"))

    if not flow_files:
        print(f"No *_Flow.csv files found in: {FLOWS_DIR}")
        return 1

    print(f"Found {len(flow_files)} flow CSV file(s).")

    successful_results = []
    failed_files = []

    for flow_file in flow_files:
        try:
            result = process_flow_file(
                flow_file,
                model,
                features,
                threshold,
            )

            if not result.empty:
                successful_results.append(result)

        except Exception as exc:
            failed_files.append((flow_file.name, str(exc)))
            print(f"\nERROR processing {flow_file.name}: {exc}")

    if successful_results:
        combined = pd.concat(
            successful_results,
            ignore_index=True,
            sort=False,
        )

        combined.to_csv(ALL_RESULTS_CSV, index=False)

        print(f"\nCombined results saved: {ALL_RESULTS_CSV}")
        print(f"Combined flow rows: {len(combined)}")

        if "Prediction" in combined.columns:
            print("\nCombined prediction counts:")
            print(combined["Prediction"].value_counts().to_string())

    if failed_files:
        print("\nFiles that could not be processed:")

        for filename, error in failed_files:
            print(f"- {filename}: {error}")

    print(
        f"\nCompleted: {len(successful_results)} file(s) processed; "
        f"{len(failed_files)} file(s) failed."
    )

    return 1 if not successful_results else 0


# ============================================================
# COMMAND-LINE INTERFACE
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="TrustLab real-time CICFlowMeter traffic detector."
    )

    mode = parser.add_mutually_exclusive_group(required=True)

    mode.add_argument(
        "--file",
        type=str,
        help="Process one CICFlowMeter *_Flow.csv file.",
    )

    mode.add_argument(
        "--all",
        action="store_true",
        help="Process every *_Flow.csv file in the flows directory.",
    )

    args = parser.parse_args()

    try:
        ensure_results_directory()
        initialise_database()

        model, features, threshold = load_configuration()

        if args.file:
            process_flow_file(
                Path(args.file),
                model,
                features,
                threshold,
            )
            return 0

        return process_all_flow_files(model, features, threshold)

    except KeyboardInterrupt:
        print("\nDetection stopped by user.")
        return 130

    except Exception as exc:
        print(f"\nDETECTOR ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
