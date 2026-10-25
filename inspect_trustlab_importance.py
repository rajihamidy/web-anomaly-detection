
from pathlib import Path
import json
import joblib

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "trustlab_rf_independent_pipeline.joblib"
SCHEMA_PATH = ROOT / "models" / "trustlab_rf_independent_schema.json"

def main():
    model = joblib.load(MODEL_PATH)

    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)

    features = schema["input_features"]

    variance_filter = model.named_steps["variance_filter"]
    classifier = model.named_steps["classifier"]

    support = variance_filter.get_support()

    if len(features) != len(support):
        raise ValueError(
            f"Schema has {len(features)} features, "
            f"but filter expects {len(support)}."
        )

    selected_features = [
        name for name, keep in zip(features, support) if keep
    ]

    importances = classifier.feature_importances_

    if len(selected_features) != len(importances):
        raise ValueError(
            f"Selected features: {len(selected_features)}; "
            f"classifier importances: {len(importances)}."
        )

    ranking = sorted(
        zip(selected_features, importances),
        key=lambda item: item[1],
        reverse=True
    )

    print("\nTOP 20 TRUSTLAB MODEL FEATURES")
    print("=" * 65)

    for rank, (name, importance) in enumerate(ranking[:20], start=1):
        print(f"{rank:2}. {name:<25} {importance:.6f}")

    print("\nTotal features:", len(selected_features))
    print("Importance sum:", round(float(importances.sum()), 6))
    print("\nRead-only inspection complete.")

if __name__ == "__main__":
    main()
