import pandas as pd

# ============================================================
# FEATURES EXCLUDED FROM THE ML MODEL
# ============================================================

EXCLUDED_TRAINING_FEATURES = {
    "CWE Flag Count",
}


# ============================================================
# CICFlowMeter LIVE NAME -> CIC-IDS-2017 TRAINING NAME
# ============================================================

LIVE_TO_TRAINING_MAP = {

    # ========================================================
    # PORT
    # ========================================================

    "Dst Port": "Destination Port",


    # ========================================================
    # PACKET COUNTS
    # ========================================================

    "Total Fwd Packet": "Total Fwd Packets",

    "Total Bwd packets": "Total Backward Packets",


    # ========================================================
    # TOTAL PACKET LENGTHS
    # ========================================================

    "Total Lengthof Fwd Packet":
        "Total Length of Fwd Packets",

    "Total Length of Fwd Packet":
        "Total Length of Fwd Packets",

    "Total Length of Bwd Packet":
        "Total Length of Bwd Packets",


# ========================================================
# FORWARD PACKET LENGTH
# ========================================================

"Fwd Packet Length Max":
    "Fwd Packet Length Max",

"Fwd Packet Length Min":
    "Fwd Packet Length Min",

"Fwd Packet Length Mean":
    "Fwd Packet Length Mean",

"Fwd Packet Length Std":
    "Fwd Packet Length Std",


# Alternative naming
"Fwd Pkt Len Max":
    "Fwd Packet Length Max",

"Fwd Pkt Len Min":
    "Fwd Packet Length Min",

"Fwd Pkt Len Mean":
    "Fwd Packet Length Mean",

"Fwd Pkt Len Std":
    "Fwd Packet Length Std",


# ========================================================
# BACKWARD PACKET LENGTH
# ========================================================

"Bwd Packet Length Max":
    "Bwd Packet Length Max",

"Bwd Packet Length Min":
    "Bwd Packet Length Min",

"Bwd Packet Length Mean":
    "Bwd Packet Length Mean",

"Bwd Packet Length Std":
    "Bwd Packet Length Std",


# Alternative naming
"Bwd Pkt Len Max":
    "Bwd Packet Length Max",

"Bwd Pkt Len Min":
    "Bwd Packet Length Min",

"Bwd Pkt Len Mean":
    "Bwd Packet Length Mean",

"Bwd Pkt Len Std":
    "Bwd Packet Length Std",

    # ========================================================
    # IAT
    # ========================================================

    "Fwd IAT Tot":
        "Fwd IAT Total",

    "Bwd IAT Tot":
        "Bwd IAT Total",


    # ========================================================
    # HEADER LENGTH
    # ========================================================

    "Fwd Header Len":
        "Fwd Header Length",

    "Bwd Header Len":
        "Bwd Header Length",


    # ========================================================
    # PACKET RATES
    # ========================================================

    "Fwd Pkts/s":
        "Fwd Packets/s",

    "Bwd Pkts/s":
        "Bwd Packets/s",



# ========================================================
# PACKET LENGTH STATISTICS
# ========================================================

# Current CICFlowMeter output
"Packet Length Min":
    "Min Packet Length",

"Packet Length Max":
    "Max Packet Length",

"Packet Length Mean":
    "Packet Length Mean",

"Packet Length Std":
    "Packet Length Std",

"Packet Length Variance":
    "Packet Length Variance",


# Alternative CICFlowMeter naming
"Pkt Len Min":
    "Min Packet Length",

"Pkt Len Max":
    "Max Packet Length",

"Pkt Len Mean":
    "Packet Length Mean",

"Pkt Len Std":
    "Packet Length Std",

"Pkt Len Var":
    "Packet Length Variance",


    # ========================================================
    # TCP FLAGS
    # ========================================================

    "FIN Flag Cnt":
        "FIN Flag Count",

    "SYN Flag Cnt":
        "SYN Flag Count",

    "RST Flag Cnt":
        "RST Flag Count",

    "PSH Flag Cnt":
        "PSH Flag Count",

    "ACK Flag Cnt":
        "ACK Flag Count",

    "URG Flag Cnt":
        "URG Flag Count",

    "ECE Flag Cnt":
        "ECE Flag Count",


    # ========================================================
    # PACKET SIZE / SEGMENT AVERAGES
    # ========================================================

    "Pkt Size Avg":
        "Average Packet Size",

    "Fwd Segment Size Avg":
        "Avg Fwd Segment Size",

    "Bwd Segment Size Avg":
        "Avg Bwd Segment Size",


    # ========================================================
    # BULK FEATURES
    # ========================================================

    "Fwd Bytes/Bulk Avg":
        "Fwd Avg Bytes/Bulk",

    "Fwd Packet/Bulk Avg":
        "Fwd Avg Packets/Bulk",

    "Fwd Bulk Rate Avg":
        "Fwd Avg Bulk Rate",

    "Bwd Bytes/Bulk Avg":
        "Bwd Avg Bytes/Bulk",

    "Bwd Packet/Bulk Avg":
        "Bwd Avg Packets/Bulk",

    "Bwd Bulk Rate Avg":
        "Bwd Avg Bulk Rate",


    # ========================================================
    # SUBFLOW
    # ========================================================

    "Subflow Fwd Packets":
        "Subflow Fwd Packets",

    "Subflow Fwd Bytes":
        "Subflow Fwd Bytes",

    "Subflow Bwd Packets":
        "Subflow Bwd Packets",

    "Subflow Bwd Bytes":
        "Subflow Bwd Bytes",


    # ========================================================
    # TCP WINDOW
    # ========================================================

    "FWD Init Win Bytes":
        "Init_Win_bytes_forward",

    "Bwd Init Win Bytes":
        "Init_Win_bytes_backward",


    # ========================================================
    # FORWARD ACTIVITY
    # ========================================================

    "Fwd Act Data Pkts":
        "act_data_pkt_fwd",

    "Fwd Seg Size Min":
        "min_seg_size_forward",
}


# ============================================================
# LIVE METADATA
# ============================================================

LIVE_METADATA_COLUMNS = {
    "Flow ID",
    "Src IP",
    "Src Port",
    "Dst IP",
    "Protocol",
    "Timestamp",
    "Label",
}


# ============================================================
# LOAD TRAINING FEATURE SCHEMA
# ============================================================

def load_training_features(path):
    """
    Read the prepared CIC-IDS-2017 feature file and return
    the canonical feature names in their original order.
    """

    df = pd.read_csv(path, nrows=0)

    features = [
        column
        for column in df.columns
        if column not in EXCLUDED_TRAINING_FEATURES
    ]

    return features


# ============================================================
# ALIGN LIVE CICFLOWMETER DATA
# ============================================================

def align_live_features(live_df, training_features):
    """
    Convert CICFlowMeter live output into the exact feature
    schema used by the ML training data.
    """

    df = live_df.copy()

    # --------------------------------------------------------
    # Rename live CICFlowMeter columns to training names
    # --------------------------------------------------------

    rename_map = {
        live: training
        for live, training in LIVE_TO_TRAINING_MAP.items()
        if live in df.columns
    }

    df = df.rename(columns=rename_map)

    # --------------------------------------------------------
    # Remove duplicate columns if any
    # --------------------------------------------------------

    df = df.loc[:, ~df.columns.duplicated()]

    # --------------------------------------------------------
    # Check missing features
    # --------------------------------------------------------

    missing = [
        feature
        for feature in training_features
        if feature not in df.columns
    ]

    if missing:

        print("\n" + "=" * 70)
        print("FEATURE ALIGNMENT ERROR")
        print("=" * 70)

        print("\nMissing training features:")
        for feature in missing:
            print(f"  - {feature}")

        print("\nActual live CICFlowMeter columns:")
        for column in live_df.columns:
            print(f"  - {column}")

        print("\n" + "=" * 70)

        raise ValueError(
            "Missing features in live CICFlowMeter data:\n"
            + "\n".join(missing)
        )
    # --------------------------------------------------------
    # Select ONLY the training features
    # and put them in EXACT training order
    # --------------------------------------------------------

    X = df[training_features].copy()

    # --------------------------------------------------------
    # Convert everything to numeric
    # --------------------------------------------------------

    X = X.apply(pd.to_numeric, errors="coerce")

    # Replace infinite values
    X = X.replace([float("inf"), float("-inf")], pd.NA)

    # Replace missing values with zero
    X = X.fillna(0)

    return X


# ============================================================
# TEST FUNCTION
# ============================================================

if __name__ == "__main__":

    TRAINING_FEATURE_FILE = (
        "datasets/prepared/CIC_IDS_2017_features.csv"
    )

    LIVE_FILE = (
        "flows/capture_1786962009.pcap_Flow.csv"
    )

    print("=" * 70)
    print("FEATURE ALIGNMENT TEST")
    print("=" * 70)

    print("\nLoading training feature schema...")

    training_features = load_training_features(
        TRAINING_FEATURE_FILE
    )

    print(
        f"Training features: {len(training_features)}"
    )

    print("\nLoading live CICFlowMeter CSV...")

    live_df = pd.read_csv(LIVE_FILE)

    print(
        f"Live rows: {len(live_df)}"
    )

    print(
        f"Live columns: {len(live_df.columns)}"
    )

    print("\nAligning features...")

    X_live = align_live_features(
        live_df,
        training_features
    )

    print("\n" + "=" * 70)
    print("ALIGNMENT SUCCESSFUL")
    print("=" * 70)

    print(
        f"\nAligned rows: {X_live.shape[0]}"
    )

    print(
        f"Aligned features: {X_live.shape[1]}"
    )

    print("\nFirst 10 features:")

    for i, feature in enumerate(X_live.columns[:10]):
        print(f"{i}: {feature}")

    print("\nLast 10 features:")

    start = max(0, len(X_live.columns) - 10)

    for i, feature in enumerate(
        X_live.columns[start:],
        start=start
    ):
        print(f"{i}: {feature}")

    print("\nFeature data types:")

    print(X_live.dtypes.value_counts())

    print("\nFirst five aligned rows:")

    print(X_live.head())