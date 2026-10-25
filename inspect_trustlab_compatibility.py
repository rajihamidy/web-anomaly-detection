import json
from pathlib import Path

import joblib
import pandas as pd

root = Path("datasets/TRUSTLab_merged")
schema_path = Path("models/trustlab_feature_schema.json")
trustlab_model_path = Path("models/trustlab_rf_pipeline.joblib")
live_model_path = Path("models/web_attack_detection_pipeline.joblib")

with open(schema_path, "r", encoding="utf-8") as f:
    schema = json.load(f)

features = schema["input_features"]

print("TRUSTLAB MODEL INPUT FEATURES:", len(features))

def find_csv_files(folder):
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and (
            p.name.lower().endswith(".csv")
            or p.name.lower().endswith(".csv.gz")
        )
    )

for category in ["API", "Benign", "WebBased"]:
    folder = root / category
    files = find_csv_files(folder)

    print(f"\n{'=' * 60}")
    print("CATEGORY:", category)
    print("FOLDER:", folder)
    print("CSV FILES FOUND:", len(files))

    for path in files:
        print("FILE:", path)

    if not files:
        print("No CSV files found in this category.")
        continue

    path = files[0]

    try:
        sample = pd.read_csv(path, compression="infer", nrows=5)
        columns = list(sample.columns)

        print("SAMPLE FILE:", path.name)
        print("COLUMN COUNT:", len(columns))
        print("FIRST 20 COLUMNS:", columns[:20])

        missing = [f for f in features if f not in columns]
        print("MODEL FEATURES MISSING:", len(missing))
        if missing:
            print("MISSING FEATURE NAMES:", missing)

        print("LABEL COLUMN CANDIDATES:", [
            c for c in columns
            if c.strip().lower() in {"label", "class", "category", "attack"}
        ])

    except Exception as exc:
        print("READ ERROR:", repr(exc))

print("\n" + "=" * 60)
print("MODEL FILE CHECK")
print("TRUSTLab model exists:", trustlab_model_path.exists())
print("Original live model exists:", live_model_path.exists())

try:
    model = joblib.load(trustlab_model_path)
    print("TRUSTLab pipeline steps:", list(model.named_steps.keys()))
    print("TRUSTLab classifier classes:",
          model.named_steps["classifier"].classes_)
except Exception as exc:
    print("TRUSTLab model inspection error:", repr(exc))

try:
    model = joblib.load(live_model_path)
    print("Live model type:", type(model).__name__)
    if hasattr(model, "n_features_in_"):
        print("Live model input features:", model.n_features_in_)
    elif hasattr(model, "named_steps"):
        for name, step in model.named_steps.items():
            if hasattr(step, "n_features_in_"):
                print(f"Live step '{name}' input features:",
                      step.n_features_in_)
except Exception as exc:
    print("Live model inspection error:", repr(exc))
