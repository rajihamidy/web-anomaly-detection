"""
Canonical feature schema for the web anomaly detection system.

The model is trained using CIC-IDS-2017 feature definitions.
CICFlowMeter live output uses slightly different column names,
so LIVE_TO_TRAINING_MAP converts the live names into the
training names.
"""

# Features that should NOT be used by the ML model.
EXCLUDED_TRAINING_FEATURES = {
    "CWE Flag Count",
}


# CICFlowMeter -> CIC-IDS-2017 feature-name mapping.
LIVE_TO_TRAINING_MAP = {

    # Port
    "Dst Port": "Destination Port",

    # Packet counts
    "Total Fwd Packet": "Total Fwd Packets",
    "Total Bwd packets": "Total Backward Packets",

    # Packet lengths
    "Total Lengthof Fwd Packet":
        "Total Length of Fwd Packets",

    "Total Length of Bwd Packet":
        "Total Length of Bwd Packets",

    "Fwd Pkt Len Max":
        "Fwd Packet Length Max",

    "Fwd Pkt Len Min":
        "Fwd Packet Length Min",

    "Fwd Pkt Len Mean":
        "Fwd Packet Length Mean",

    "Fwd Pkt Len Std":
        "Fwd Packet Length Std",

    "Bwd Pkt Len Max":
        "Bwd Packet Length Max",

    "Bwd Pkt Len Min":
        "Bwd Packet Length Min",

    "Bwd Pkt Len Mean":
        "Bwd Packet Length Mean",

    "Bwd Pkt Len Std":
        "Bwd Packet Length Std",

    # IAT
    "Fwd IAT Tot":
        "Fwd IAT Total",

    "Bwd IAT Tot":
        "Bwd IAT Total",

    # Header lengths
    "Fwd Header Len":
        "Fwd Header Length",

    "Bwd Header Len":
        "Bwd Header Length",

    # Packet rates
    "Fwd Pkts/s":
        "Fwd Packets/s",

    "Bwd Pkts/s":
        "Bwd Packets/s",

    # Packet length statistics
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

    # Flags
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

    # Ratios / averages
    "Pkt Size Avg":
        "Average Packet Size",

    "Fwd Seg Size Avg":
        "Avg Fwd Segment Size",

    "Bwd Seg Size Avg":
        "Avg Bwd Segment Size",

    # Bulk statistics
    "Fwd Byts/b Avg":
        "Fwd Avg Bytes/Bulk",

    "Fwd Pkts/b Avg":
        "Fwd Avg Packets/Bulk",

    "Fwd Blk Rate Avg":
        "Fwd Avg Bulk Rate",

    "Bwd Byts/b Avg":
        "Bwd Avg Bytes/Bulk",

    "Bwd Pkts/b Avg":
        "Bwd Avg Packets/Bulk",

    "Bwd Blk Rate Avg":
        "Bwd Avg Bulk Rate",

    # Subflows
    "Subflow Fwd Pkts":
        "Subflow Fwd Packets",

    "Subflow Fwd Byts":
        "Subflow Fwd Bytes",

    "Subflow Bwd Pkts":
        "Subflow Bwd Packets",

    "Subflow Bwd Byts":
        "Subflow Bwd Bytes",

    # TCP window
    "Init Fwd Win Byts":
        "Init_Win_bytes_forward",

    "Init Bwd Win Byts":
        "Init_Win_bytes_backward",

    # Activity
    "Fwd Act Data Pkts":
        "act_data_pkt_fwd",

    "Fwd Seg Size Min":
        "min_seg_size_forward",
}


# Columns in live CICFlowMeter output that are metadata
# rather than ML features.
LIVE_METADATA_COLUMNS = {
    "Flow ID",
    "Src IP",
    "Src Port",
    "Dst IP",
    "Protocol",
    "Timestamp",
    "Label",
}


def get_training_features(training_columns):
    """
    Return the final canonical training feature list.
    """
    return [
        col
        for col in training_columns
        if col not in EXCLUDED_TRAINING_FEATURES
        and col != "Label"
    ]