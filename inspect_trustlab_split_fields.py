from pathlib import Path
import pandas as pd
import json

root = Path("datasets/TRUSTLab_merged")
schema_path = Path("models/trustlab_feature_schema.json")

with open(schema_path, "r", encoding="utf-8") as f:
    schema = json.load(f)

features = set(schema["input_features"])

keywords = [
    "flow id", "flow_id", "timestamp", "time", "date",
    "session", "capture", "pcap", "file name", "filename",
    "src ip", "source ip", "dst ip", "destination ip",
    "src address", "dst address", "source address",
    "destination address", "connection id", "trace"
]

categories = ["API", "Benign", "WebBased"]

for category in categories:
    files = sorted((root / category).glob("*.csv.gz"))
    print("\n" + "=" * 70)
    print(f"CATEGORY: {category}")

    if not files:
        print("No compressed CSV found.")
        continue

    path = files[0]
    try:
        columns = pd.read_csv(path, compression="gzip", nrows=0).columns.tolist()
    except Exception as exc:
        print(f"Could not read header: {exc}")
        continue

    print(f"File: {path.name}")
    print(f"Total columns: {len(columns)}")
    print("Columns potentially useful for grouped/time-based splitting:")

    candidates = [
        col for col in columns
        if any(word in col.lower() for word in keywords)
    ]

    if candidates:
        for col in candidates:
            print(f"  {col}" + (" [MODEL FEATURE]" if col in features else " [NOT IN MODEL FEATURES]"))
    else:
        print("  No obvious identifier fields found by name.")

    print("\nColumns outside the 70-feature model schema:")
    extras = [col for col in columns if col not in features]
    print(", ".join(extras) if extras else "None")

print("\nInspection complete. This checks column names only; it does not prove")
print("that any identifier is unique or suitable for a group-based split.")
