
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent

LIVE_FILE = ROOT / "flows" / (
    "trustlab_live_20261025_074141.pcap_Flow.csv"
)
BENIGN_FILE = (
    ROOT / "datasets" / "TRUSTLab_merged"
    / "Benign" / "Benign.csv.gz"
)
SCHEMA_FILE = ROOT / "models" / "trustlab_rf_independent_schema.json"
MODEL_FILE = ROOT / "models" / "trustlab_rf_independent_pipeline.joblib"
THRESHOLD_FILE = ROOT / "models" / "trustlab_rf_independent_threshold.json"

CHUNK_SIZE = 100_000
SAMPLE_PER_CHUNK = 1_000
RANDOM_SEED = 42


# Alternative names used by different CICFlowMeter CSV exports.
ALIASES = {
    "Tot Fwd Pkts": ["Total Fwd Packet", "Total Fwd Packets"],
    "Tot Bwd Pkts": ["Total Bwd packets", "Total Bwd Packets"],
    "TotLen Fwd Pkts": [
        "Total Length of Fwd Packet",
        "Total Length of Fwd Packets",
    ],
    "TotLen Bwd Pkts": [
        "Total Length of Bwd Packet",
        "Total Length of Bwd Packets",
    ],

    "Fwd Pkt Len Max": ["Fwd Packet Length Max"],
    "Fwd Pkt Len Min": ["Fwd Packet Length Min"],
    "Fwd Pkt Len Mean": ["Fwd Packet Length Mean"],
    "Fwd Pkt Len Std": [
        "FwdPkt Len Std",
        "Fwd Packet Length Std",
    ],
    "FwdPkt Len Std": [
        "Fwd Pkt Len Std",
        "Fwd Packet Length Std",
    ],

    "Bwd Pkt Len Max": ["Bwd Packet Length Max"],
    "Bwd Pkt Len Min": ["Bwd Packet Length Min"],
    "Bwd Pkt Len Mean": ["Bwd Packet Length Mean"],
    "Bwd Pkt Len Std": ["Bwd Packet Length Std"],

    "Pkt Len Min": ["Packet Length Min"],
    "Pkt Len Max": ["Packet Length Max"],
    "Pkt Len Mean": ["Packet Length Mean"],
    "Pkt Len Std": ["Packet Length Std"],
    "Pkt Len Var": ["Packet Length Variance"],

    "Flow Pkts/s": ["Flow Packets/s"],
    "Flow Byts/s": ["Flow Bytes/s"],
    "Fwd IAT Tot": ["Fwd IAT Total"],
    "Bwd IAT Tot": ["Bwd IAT Total"],

    "FIN Flag Cnt": ["FIN Flag Count"],
    "SYN Flag Cnt": ["SYN Flag Count"],
    "RST Flag Cnt": ["RST Flag Count"],
    "PSH Flag Cnt": ["PSH Flag Count"],
    "ACK Flag Cnt": ["ACK Flag Count"],
    "URG Flag Cnt": ["URG Flag Count"],
    "ECE FlagCnt": ["ECE Flag Count"],
    "ECE Flag Cnt": ["ECE FlagCnt", "ECE Flag Count"],

    "Fwd Byts/b Avg": ["Fwd Bytes/Bulk Avg"],
    "Fwd Pkts/b Avg": ["Fwd Packet/Bulk Avg"],
    "Fwd Blk Rate Avg": ["Fwd Bulk Rate Avg"],
    "Bwd Byts/b Avg": ["Bwd Bytes/Bulk Avg"],
    "Bwd Pkts/b Avg": ["Bwd Packet/Bulk Avg"],
    "Bwd Blk Rate Avg": ["Bwd Bulk Rate Avg"],

    "Fwd Header Len": ["Fwd Header Length"],
    "Bwd Header Len": ["Bwd Header Length"],

    "Subflow Fwd Pkts": ["Subflow Fwd Packets"],
    "Subflow Fwd Byts": ["Subflow Fwd Bytes"],
    "Subflow Bwd Pkts": ["Subflow Bwd Packets"],
    "Subflow Bwd Byts": ["Subflow Bwd Bytes"],

    "Init Fwd Win Byts": [
        "FWD Init Win Bytes",
        "Init Fwd Win Byts",
    ],
    "Init Bwd Win Byts": ["Bwd Init Win Bytes"],

    "Fwd Seg Size Avg": ["Fwd Segment Size Avg"],
    "Bwd Seg Size Avg": ["Bwd Segment Size Avg"],
    "Pkt Size Avg": ["Average Packet Size"],
}


def resolve_column(feature, columns):
    """Find the source column corresponding to a model feature."""
    if feature in columns:
        return feature

    for alternative in ALIASES.get(feature, []):
        if alternative in columns:
            return alternative

    return None


def numeric_features(df, features):
    """Align numeric columns to the model's expected feature names."""
    result = pd.DataFrame(index=df.index)

    for feature in features:
        source = resolve_column(feature, df.columns)

        if source is not None:
            result[feature] = pd.to_numeric(
                df[source], errors="coerce"
            )

    return result


def clean_numeric_values(frame):
    """Replace infinite values with missing values for diagnostics."""
    return frame.replace([np.inf, -np.inf], np.nan)


def describe_frame(name, frame, features):
    print(f"\n--- {name} ---")
    print("Rows:", len(frame))

    for feature in features:
        if feature not in frame.columns:
            continue

        values = pd.to_numeric(
            frame[feature], errors="coerce"
        )
        values = values.replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        if values.empty:
            print(f"{feature}: no usable numeric values")
            continue

        print(
            f"{feature}: "
            f"zero={100 * (values == 0).mean():.1f}% | "
            f"median={values.median():.4g} | "
            f"p95={values.quantile(0.95):.4g} | "
            f"max={values.max():.4g}"
        )


def sample_benign_dataset(features):
    """
    Scan the entire gzip CSV in chunks and sample rows from each chunk.
    This avoids sampling only the beginning of a potentially ordered file.
    """
    benign_parts = []
    rng = np.random.default_rng(RANDOM_SEED)
    chunk_count = 0
    total_rows_scanned = 0

    print("\nScanning benign dataset in chunks...")

    for chunk in pd.read_csv(
        BENIGN_FILE,
        compression="gzip",
        chunksize=CHUNK_SIZE,
        low_memory=False,
    ):
        chunk_count += 1
        total_rows_scanned += len(chunk)

        take = min(SAMPLE_PER_CHUNK, len(chunk))

        if take == 0:
            continue

        sampled = chunk.sample(
            n=take,
            random_state=int(
                rng.integers(0, 2**31 - 1)
            ),
        )

        benign_parts.append(
            numeric_features(sampled, features)
        )

        if chunk_count % 10 == 0:
            print(
                f"Chunks scanned: {chunk_count:,} | "
                f"Rows scanned: {total_rows_scanned:,}"
            )

    if not benign_parts:
        raise ValueError("No rows were sampled from the benign dataset.")

    benign = pd.concat(
        benign_parts,
        ignore_index=True,
    )

    print("\nBenign dataset scan complete.")
    print("Chunks scanned:", chunk_count)
    print("Total source rows scanned:", f"{total_rows_scanned:,}")
    print("Benign rows sampled across file:", f"{len(benign):,}")

    return benign


def main():
    required_files = (
        LIVE_FILE,
        BENIGN_FILE,
        SCHEMA_FILE,
        MODEL_FILE,
        THRESHOLD_FILE,
    )

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    with open(SCHEMA_FILE, "r", encoding="utf-8") as file:
        schema = json.load(file)

    with open(THRESHOLD_FILE, "r", encoding="utf-8") as file:
        threshold_data = json.load(file)

    features = schema["input_features"]
    threshold = float(threshold_data["threshold"])
    pipeline = joblib.load(MODEL_FILE)

    print("=" * 65)
    print("TRUSTLAB LIVE-VS-BENIGN DIAGNOSTIC")
    print("=" * 65)
    print("Expected model features:", len(features))
    print("Decision threshold:", threshold)
    print("Live file:", LIVE_FILE.name)
    print("Benign file:", BENIGN_FILE.name)

    # ---------------------------------------------------------
    # 1. Load and align the live capture.
    # ---------------------------------------------------------
    live_raw = pd.read_csv(
        LIVE_FILE,
        low_memory=False,
    )

    live = numeric_features(live_raw, features)

    missing_live = [
        feature for feature in features
        if feature not in live.columns
    ]

    print("\n--- LIVE FEATURE MAPPING ---")
    print("Live rows:", len(live_raw))
    print("Live features mapped:", len(live.columns))
    print("Missing live features:", missing_live)

    if missing_live:
        raise ValueError(
            "Some live model features are missing. "
            "Resolve the mappings before continuing."
        )

    # ---------------------------------------------------------
    # 2. Sample benign rows throughout the complete gzip file.
    # ---------------------------------------------------------
    benign = sample_benign_dataset(features)

    missing_benign = [
        feature for feature in features
        if feature not in benign.columns
    ]

    print("\n--- BENIGN FEATURE MAPPING ---")
    print("Benign features mapped:", len(benign.columns))
    print("Missing benign features:", missing_benign)

    if missing_benign:
        raise ValueError(
            "Some benign model features are missing. "
            "Resolve the mappings before comparing."
        )

    # ---------------------------------------------------------
    # 3. Compare selected feature distributions.
    # ---------------------------------------------------------
    describe_features = [
        "Src Port",
        "Dst Port",
        "Protocol",
        "Flow Duration",
        "Flow Byts/s",
        "Down/Up Ratio",
        "Fwd Byts/b Avg",
        "Fwd Pkts/b Avg",
        "Fwd Blk Rate Avg",
        "Bwd Byts/b Avg",
        "Bwd Pkts/b Avg",
        "Bwd Blk Rate Avg",
        "Pkt Len Max",
        "Pkt Len Mean",
    ]

    describe_features = [
        feature for feature in describe_features
        if feature in features
    ]

    describe_frame(
        "LIVE CAPTURE",
        clean_numeric_values(live),
        describe_features,
    )

    describe_frame(
        "BENIGN DATASET SAMPLE",
        clean_numeric_values(benign),
        describe_features,
    )

    # ---------------------------------------------------------
    # 4. Compare zero rates and distribution summaries.
    # ---------------------------------------------------------
    print("\n--- ZERO-RATE COMPARISON FOR MODEL FEATURES ---")

    rows = []

    for feature in features:
        live_values = clean_numeric_values(
            live[feature]
        ).dropna()

        benign_values = clean_numeric_values(
            benign[feature]
        ).dropna()

        if live_values.empty or benign_values.empty:
            continue

        live_zero = 100 * (live_values == 0).mean()
        benign_zero = 100 * (benign_values == 0).mean()

        rows.append({
            "Feature": feature,
            "LiveZeroPct": live_zero,
            "BenignZeroPct": benign_zero,
            "ZeroRateGap": abs(live_zero - benign_zero),
            "LiveMedian": live_values.median(),
            "BenignMedian": benign_values.median(),
            "LiveP95": live_values.quantile(0.95),
            "BenignP95": benign_values.quantile(0.95),
        })

    comparison = pd.DataFrame(rows)

    if comparison.empty:
        print("No features had usable values in both datasets.")
    else:
        print(
            comparison.sort_values(
                "ZeroRateGap",
                ascending=False,
            )
            .head(25)
            .round(4)
            .to_string(index=False)
        )

    # ---------------------------------------------------------
    # 5. Run read-only predictions on the live capture.
    # ---------------------------------------------------------
    print("\n--- MODEL PREDICTIONS ON LIVE CAPTURE (READ-ONLY) ---")

    # Replace infinite values with NaN so the model pipeline can
    # handle them using its configured preprocessing, if supported.
    live_for_prediction = live[features].replace(
        [np.inf, -np.inf], np.nan
    )

    probabilities = pipeline.predict_proba(
        live_for_prediction
    )[:, 1]

    predictions = probabilities >= threshold

    print("Threshold:", threshold)
    print("Live rows:", len(live))
    print("Predicted NORMAL:", int((~predictions).sum()))
    print("Predicted ATTACK:", int(predictions.sum()))

    print(
        "\nAttack probability quantiles:\n",
        pd.Series(probabilities)
        .quantile([0, 0.25, 0.5, 0.75, 0.9, 1])
        .to_string(),
    )

    print(
        "\nNote: ATTACK means the model classified the flow as an attack. "
        "It does not confirm that the flow is a real cyberattack."
    )

    print(
        "\nDiagnostic complete. "
        "No database, model, threshold, or source dataset was changed."
    )


if __name__ == "__main__":
    main()
