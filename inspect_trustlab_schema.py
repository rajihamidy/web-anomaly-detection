
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent

SCHEMA_FILE = (
    ROOT / "models" / "trustlab_rf_independent_schema.json"
)
LIVE_FILE = (
    ROOT / "flows" /
    "trustlab_live_20261025_074141.pcap_Flow.csv"
)


def main():
    with open(SCHEMA_FILE, "r", encoding="utf-8") as file:
        schema = json.load(file)

    live = pd.read_csv(
        LIVE_FILE,
        nrows=5,
        low_memory=False,
    )

    features = schema["input_features"]

    print("=" * 65)
    print("TRUSTLAB MODEL SCHEMA INSPECTION")
    print("=" * 65)

    print("\nMODEL FEATURES (70 expected)")
    for index, feature in enumerate(features, start=1):
        print(f"{index:02d}. {feature}")

    print("\nLIVE CSV HEADERS")
    for index, column in enumerate(live.columns, start=1):
        print(f"{index:02d}. {column}")

    print("\nFEATURE NAME MATCHES")
    live_columns = set(live.columns)

    for feature in features:
        if feature in live_columns:
            print(f"EXACT: {feature}")
        else:
            print(f"ALIAS REQUIRED: {feature}")

    print("\nSCHEMA METADATA")
    for key, value in schema.items():
        if key != "input_features":
            print(f"{key}: {value}")

    print("\nInspection complete. No files were modified.")


if __name__ == "__main__":
    main()
