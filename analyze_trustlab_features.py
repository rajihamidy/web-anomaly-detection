import json
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

model_path = Path("models/trustlab_rf_pipeline.joblib")
schema_path = Path("models/trustlab_feature_schema.json")
output_dir = Path("results")
output_dir.mkdir(parents=True, exist_ok=True)

pipeline = joblib.load(model_path)

with open(schema_path, "r", encoding="utf-8") as f:
    schema = json.load(f)

input_features = schema["input_features"]

variance_filter = pipeline.named_steps["variance_filter"]
classifier = pipeline.named_steps["classifier"]

# Match importance values to the features retained by the pipeline.
retained_features = [
    feature
    for feature, keep in zip(
        input_features,
        variance_filter.get_support()
    )
    if keep
]

importances = classifier.feature_importances_

if len(retained_features) != len(importances):
    raise ValueError(
        "Feature names do not match the trained classifier."
    )

ranking = pd.DataFrame({
    "Feature": retained_features,
    "Importance": importances
}).sort_values("Importance", ascending=False)

csv_path = output_dir / "trustlab_feature_importance.csv"
png_path = output_dir / "trustlab_feature_importance_top20.png"

ranking.to_csv(csv_path, index=False)

top20 = ranking.head(20).sort_values("Importance")

plt.figure(figsize=(11, 8))
plt.barh(top20["Feature"], top20["Importance"])
plt.xlabel("Random Forest Gini Importance")
plt.ylabel("Network Flow Feature")
plt.title("TRUSTLab Random Forest: Top 20 Feature Importances")
plt.tight_layout()
plt.savefig(png_path, dpi=300, bbox_inches="tight")
plt.close()

print("\nTOP 20 FEATURES")
print(ranking.head(20).to_string(index=False))

print("\nSaved ranking:", csv_path.resolve())
print("Saved plot:", png_path.resolve())
