
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent

SCHEMA_PATH = ROOT / "models" / "trustlab_rf_independent_schema.json"
LIVE_PATH = ROOT / "flows" / "trustlab_live_20261025_074141.pcap_Flow.csv"


ALIASES = {
    "Src Port": "Src Port",
    "Dst Port": "Dst Port",
    "Protocol": "Protocol",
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

    "Pkt Len Min": "Packet Length Min",
    "Pkt Len Max": "Packet Length Max",
    "Pkt Len Mean": "Packet Length Mean",
    "Pkt Len Std": "Packet Length Std",
    "Pkt Len Var": "Packet Length Variance",

    "Flow Pkts/s": "Flow Packets/s",
    "Flow Byts/s": "Flow Bytes/s",
    "Flow IAT Mean": "Flow IAT Mean",
    "Flow IAT Std": "Flow IAT Std",
    "Flow IAT Max": "Flow IAT Max",
    "Flow IAT Min": "Flow IAT Min",

    "Fwd IAT Tot": "Fwd IAT Total",
    "Fwd IAT Mean": "Fwd IAT Mean",
    "Fwd IAT Std": "Fwd IAT Std",
    "Fwd IAT Max": "Fwd IAT Max",
    "Fwd IAT Min": "Fwd IAT Min",
    "Bwd IAT Tot": "Bwd IAT Total",
    "Bwd IAT Mean": "Bwd IAT Mean",
    "Bwd IAT Std": "Bwd IAT Std",
    "Bwd IAT Max": "Bwd IAT Max",
    "Bwd IAT Min": "Bwd IAT Min",
    "Fwd Seg Size Avg": ["Fwd Segment Size Avg"],
"Bwd Seg Size Avg": ["Bwd Segment Size Avg"],

    "FIN Flag Cnt": "FIN Flag Count",
    "SYN Flag Cnt": "SYN Flag Count",
    "RST Flag Cnt": "RST Flag Count",
    "PSH Flag Cnt": "PSH Flag Count",
    "ACK Flag Cnt": "ACK Flag Count",
    "URG Flag Cnt": "URG Flag Count",
    "ECE Flag Cnt": "ECE Flag Count",

    "Down/Up Ratio": "Down/Up Ratio",
    "Pkt Size Avg": "Average Packet Size",
"Fwd Seg Size Avg": "Fwd Segment Size Avg",
"Bwd Seg Size Avg": "Bwd Segment Size Avg",

    "Fwd Byts/b Avg": "Fwd Bytes/Bulk Avg",
    "Bwd Byts/b Avg": "Bwd Bytes/Bulk Avg",
    "Fwd Pkts/b Avg": "Fwd Packet/Bulk Avg",
    "Bwd Pkts/b Avg": "Bwd Packet/Bulk Avg",
    "Fwd Blk Rate Avg": "Fwd Bulk Rate Avg",
    "Bwd Blk Rate Avg": "Bwd Bulk Rate Avg",

    "Fwd Header Len": "Fwd Header Length",
    "Bwd Header Len": "Bwd Header Length",
    "Subflow Fwd Pkts": "Subflow Fwd Packets",
    "Subflow Fwd Byts": "Subflow Fwd Bytes",
    "Subflow Bwd Pkts": "Subflow Bwd Packets",
    "Subflow Bwd Byts": "Subflow Bwd Bytes",

    "Init Fwd Win Byts": "FWD Init Win Bytes",
    "Init Bwd Win Byts": "Bwd Init Win Bytes",
    "Active Mean": "Active Mean",
    "Active Max": "Active Max",
    "Idle Mean": "Idle Mean",
    "Idle Max": "Idle Max",
}


def main():
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)

    expected = schema["input_features"]
    live = pd.read_csv(LIVE_PATH, low_memory=False)
    live.columns = live.columns.str.strip()

    print("LIVE FILE:", LIVE_PATH.name)
    print("Live rows:", len(live))
    print("Expected model features:", len(expected))

    print("\nHIGH-IMPORTANCE FEATURE CHECK")
    print("-" * 90)

    important = [
        "Src Port", "Bwd Byts/b Avg", "Down/Up Ratio",
        "Dst Port", "Fwd Byts/b Avg", "Pkt Len Max",
        "Pkt Len Mean", "Fwd Seg Size Avg", "Pkt Size Avg",
        "Fwd Pkt Len Mean", "Bwd Seg Size Avg", "Fwd Pkts/b Avg",
        "Bwd Pkts/b Avg", "Bwd Blk Rate Avg", "Fwd Blk Rate Avg",
        "Flow Byts/s",
    ]

    for feature in important:
        column = ALIASES.get(feature, feature)

        if column not in live.columns:
            print(f"\n{feature}: MISSING LIVE COLUMN ({column})")
            continue

        values = pd.to_numeric(live[column], errors="coerce")
        print(f"\n{feature}  <-  {column}")
        print("  missing:", int(values.isna().sum()))
        print("  zero %:", round(float(values.eq(0).mean() * 100), 2))
        print("  min:", values.min())
        print("  median:", values.median())
        print("  max:", values.max())

    print("\nFEATURES WITHOUT A DIRECT NAME MATCH OR EXPLICIT ALIAS")
    for feature in expected:
        if feature not in live.columns and feature not in ALIASES:
            print("  ", feature)

    print("\nRead-only check complete. No files modified.")

if __name__ == "__main__":
    main()
