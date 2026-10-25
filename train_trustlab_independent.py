import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, precision_recall_curve
)

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path.cwd()
DATA_ROOT = ROOT / "datasets" / "TRUSTLab_merged"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SCHEMA_PATH = MODEL_DIR / "trustlab_feature_schema.json"

SAMPLE_CAP = 30_000
CHUNK_SIZE = 100_000
RANDOM_STATE = 42

# PortScan is intentionally excluded because its source file was corrupt.
CATEGORIES = [
    "API", "Benign", "Bruteforce", "BufferOverflow",
    "C2Beaconing", "DDoS", "DNS", "DoS", "Evasion",
    "Exfiltration", "Exploitation", "MITM",
    "Slowloris", "TLSSSL", "WebBased"
]

if not DATA_ROOT.exists():
    raise FileNotFoundError(f"Dataset directory not found: {DATA_ROOT}")

if not SCHEMA_PATH.exists():
    raise FileNotFoundError(f"Feature schema not found: {SCHEMA_PATH}")

with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
    schema = json.load(f)

FEATURES = schema.get("input_features")
if not FEATURES:
    raise ValueError("The schema does not contain a non-empty input_features list.")

print("=" * 70)
print("TRUSTLAB INDEPENDENT HELD-OUT EVALUATION")
print("=" * 70)
print(f"Project: {ROOT}")
print(f"Feature count: {len(FEATURES)}")
print(f"Maximum sample per category: {SAMPLE_CAP:,}")
print("Existing live model will not be modified.")
print()

# ------------------------------------------------------------
# 1. Read each category and retain a reproducible random sample.
# ------------------------------------------------------------
sampled_frames = []
rng = np.random.default_rng(RANDOM_STATE)
category_counts = {}

for category in CATEGORIES:
    folder = DATA_ROOT / category
    files = sorted(folder.glob("*.csv.gz")) if folder.exists() else []

    if not files:
        print(f"SKIP: no .csv.gz file found for {category}")
        continue

    if len(files) > 1:
        print(
            f"WARNING: {category} has {len(files)} compressed CSV files; "
            f"using {files[0].name} only."
        )

    csv_path = files[0]
    print(f"Sampling {category}: {csv_path}")

    sample = pd.DataFrame()
    total_rows = 0

    try:
        for chunk in pd.read_csv(
            csv_path,
            compression="gzip",
            chunksize=CHUNK_SIZE,
            low_memory=False
        ):
            total_rows += len(chunk)

            # Ensure every model feature exists, even if a file omits one.
            for feature in FEATURES:
                if feature not in chunk.columns:
                    chunk[feature] = np.nan

            chunk = chunk[FEATURES].copy()

            for feature in FEATURES:
                chunk[feature] = pd.to_numeric(
                    chunk[feature], errors="coerce"
                )

            chunk.replace([np.inf, -np.inf], np.nan, inplace=True)

            # Random-priority sampling: keep the lowest random keys.
            chunk["_sample_key"] = rng.random(len(chunk))
            sample = pd.concat([sample, chunk], ignore_index=True)

            if len(sample) > SAMPLE_CAP:
                sample = sample.nsmallest(SAMPLE_CAP, "_sample_key")

        if total_rows == 0:
            print(f"SKIP: {category} file contains no rows.")
            continue

        sample = sample.drop(columns=["_sample_key"])
        sample["category"] = category
        sample["target"] = (category != "Benign").astype(int) if False else int(category != "Benign")

        # The target is binary: 0 = Benign, 1 = attack.
        category_counts[category] = {
            "rows_scanned": int(total_rows),
            "rows_sampled": int(len(sample))
        }

        sampled_frames.append(sample)
        print(f"  Scanned: {total_rows:,}; retained: {len(sample):,}")

    except (EOFError, OSError, ValueError) as exc:
        print(f"SKIP: failed to read {category}: {exc}")

if len(sampled_frames) < 3:
    raise RuntimeError(
        "Too few valid category files were loaded. Check the dataset folders."
    )

data = pd.concat(sampled_frames, ignore_index=True)
data = data.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

if data["target"].nunique() != 2:
    raise RuntimeError("The sampled dataset does not contain both classes.")

if not {"Benign", "API", "WebBased"}.issubset(set(data["category"].unique())):
    raise RuntimeError(
        "Benign, API, and WebBased must all load successfully for the requested comparisons."
    )

print()
print("Sampled category counts:")
print(data["category"].value_counts().sort_index().to_string())
print(f"\nTotal sampled rows: {len(data):,}")

# ------------------------------------------------------------
# 2. Stratified 70% training / 10% validation / 20% test split.
# ------------------------------------------------------------
train_val, test = train_test_split(
    data,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=data["category"]
)

train, validation = train_test_split(
    train_val,
    test_size=0.125,  # 12.5% of 80% = 10% of the full dataset
    random_state=RANDOM_STATE,
    stratify=train_val["category"]
)

print("\nSplit sizes:")
print(f"  Training:   {len(train):,} ({len(train) / len(data):.1%})")
print(f"  Validation: {len(validation):,} ({len(validation) / len(data):.1%})")
print(f"  Test:       {len(test):,} ({len(test) / len(data):.1%})")

X_train = train[FEATURES]
y_train = train["target"].astype(int)

X_val = validation[FEATURES]
y_val = validation["target"].astype(int)

X_test = test[FEATURES]
y_test = test["target"].astype(int)

# ------------------------------------------------------------
# 3. Fit preprocessing and classifier on training data only.
# ------------------------------------------------------------
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("variance_filter", VarianceThreshold()),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=24,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ))
])

print("\nTraining the experimental model...")
pipeline.fit(X_train, y_train)
print("Training completed.")

# ------------------------------------------------------------
# 4. Select the classification threshold on validation only.
# ------------------------------------------------------------
val_probabilities = pipeline.predict_proba(X_val)[:, 1]
precision, recall, thresholds = precision_recall_curve(
    y_val, val_probabilities
)

if len(thresholds) == 0:
    raise RuntimeError("Could not derive a decision threshold from validation data.")

denominator = precision[:-1] + recall[:-1]
f1_values = np.divide(
    2 * precision[:-1] * recall[:-1],
    denominator,
    out=np.zeros_like(denominator),
    where=denominator != 0
)

best_index = int(np.nanargmax(f1_values))
threshold = float(thresholds[best_index])

print(f"Validation-selected threshold: {threshold:.8f}")
print(f"Validation best F1: {f1_values[best_index]:.6f}")

# ------------------------------------------------------------
# 5. Evaluate once on the held-out test data.
# ------------------------------------------------------------
test_probabilities = pipeline.predict_proba(X_test)[:, 1]
test_predictions = (test_probabilities >= threshold).astype(int)

def calculate_metrics(y_true, probabilities, predictions):
    result = {
        "rows": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(
            y_true, predictions, zero_division=0
        )),
        "recall": float(recall_score(
            y_true, predictions, zero_division=0
        )),
        "f1": float(f1_score(
            y_true, predictions, zero_division=0
        )),
        "confusion_matrix": confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).tolist()
    }

    if len(np.unique(y_true)) == 2:
        result["roc_auc"] = float(
            roc_auc_score(y_true, probabilities)
        )
        result["average_precision"] = float(
            average_precision_score(y_true, probabilities)
        )
    else:
        result["roc_auc"] = None
        result["average_precision"] = None

    return result

evaluations = {}

evaluations["overall_test"] = calculate_metrics(
    y_test, test_probabilities, test_predictions
)

# Category-specific binary comparisons against the benign test subset.
test_metadata = test[["category", "target"]].copy()
test_metadata["probability"] = test_probabilities
test_metadata["prediction"] = test_predictions

for category in ["API", "WebBased"]:
    subset_mask = test_metadata["category"].isin(["Benign", category])
    subset = test_metadata.loc[subset_mask]

    evaluations[f"{category.lower()}_vs_benign_test"] = calculate_metrics(
        subset["target"].to_numpy(),
        subset["probability"].to_numpy(),
        subset["prediction"].to_numpy()
    )

print("\nHELD-OUT TEST RESULTS")
print("=" * 70)

for name, metrics in evaluations.items():
    print(f"\n{name}")
    print(f"  Rows:      {metrics['rows']:,}")
    print(f"  Accuracy:  {metrics['accuracy']:.4%}")
    print(f"  Precision: {metrics['precision']:.4%}")
    print(f"  Recall:    {metrics['recall']:.4%}")
    print(f"  F1:        {metrics['f1']:.4%}")
    if metrics["roc_auc"] is not None:
        print(f"  ROC-AUC:   {metrics['roc_auc']:.4%}")
        print(f"  Avg Prec.: {metrics['average_precision']:.4%}")
    print(f"  CM [[TN, FP], [FN, TP]]: {metrics['confusion_matrix']}")

# ------------------------------------------------------------
# 6. Save all outputs to new, separate paths.
# ------------------------------------------------------------
model_path = MODEL_DIR / "trustlab_rf_independent_pipeline.joblib"
schema_path = MODEL_DIR / "trustlab_rf_independent_schema.json"
threshold_path = MODEL_DIR / "trustlab_rf_independent_threshold.json"

joblib.dump(pipeline, model_path)

independent_schema = {
    "model_kind": "experimental_binary_trustlab_random_forest",
    "input_features": FEATURES,
    "target_mapping": {"Benign": 0, "Attack": 1},
    "categories_included": sorted(data["category"].unique().tolist()),
    "categories_excluded": ["PortScan"],
    "sampling_cap_per_category": SAMPLE_CAP,
    "random_state": RANDOM_STATE,
    "split_proportions": {
        "train": len(train) / len(data),
        "validation": len(validation) / len(data),
        "test": len(test) / len(data)
    },
    "evaluation_note": (
        "Stratified row-level split. Does not guarantee session/capture separation."
    )
}

with open(schema_path, "w", encoding="utf-8") as f:
    json.dump(independent_schema, f, indent=2)

threshold_info = {
    "threshold": threshold,
    "selection_method": "maximum validation F1",
    "validation_f1_at_selected_threshold": float(f1_values[best_index]),
    "random_state": RANDOM_STATE
}

with open(threshold_path, "w", encoding="utf-8") as f:
    json.dump(threshold_info, f, indent=2)

with open(RESULTS_DIR / "trustlab_independent_evaluation.json", "w", encoding="utf-8") as f:
    json.dump({
        "sampling": category_counts,
        "split_rows": {
            "total": len(data),
            "train": len(train),
            "validation": len(validation),
            "test": len(test)
        },
        "threshold": threshold_info,
        "evaluations": evaluations
    }, f, indent=2)

# Machine-readable summary table.
summary_rows = []
for name, metrics in evaluations.items():
    summary_rows.append({
        "evaluation": name,
        "rows": metrics["rows"],
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "roc_auc": metrics["roc_auc"],
        "average_precision": metrics["average_precision"],
        "tn": metrics["confusion_matrix"][0][0],
        "fp": metrics["confusion_matrix"][0][1],
        "fn": metrics["confusion_matrix"][1][0],
        "tp": metrics["confusion_matrix"][1][1],
        "threshold": threshold
    })

pd.DataFrame(summary_rows).to_csv(
    RESULTS_DIR / "trustlab_independent_evaluation.csv", index=False
)

# Save test predictions for later error analysis.
predictions_output = test[["category", "target"]].copy()
predictions_output["attack_probability"] = test_probabilities
predictions_output["predicted_class"] = test_predictions
predictions_output.to_csv(
    RESULTS_DIR / "trustlab_independent_test_predictions.csv", index=False
)

# Full overall classification report.
report = classification_report(
    y_test,
    test_predictions,
    labels=[0, 1],
    target_names=["Benign", "Attack"],
    output_dict=True,
    zero_division=0
)

with open(RESULTS_DIR / "trustlab_independent_classification_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

def save_confusion_matrix(cm, title, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(cm)
    ax.set_title(title)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_xticks([0, 1], labels=["Benign", "Attack"])
    ax.set_yticks([0, 1], labels=["Benign", "Attack"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{cm[i][j]:,}",
                ha="center", va="center"
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)

save_confusion_matrix(
    np.array(evaluations["overall_test"]["confusion_matrix"]),
    "TRUSTLab Independent Test Confusion Matrix",
    RESULTS_DIR / "trustlab_independent_confusion_matrix.png"
)

for category in ["API", "WebBased"]:
    key = f"{category.lower()}_vs_benign_test"
    save_confusion_matrix(
        np.array(evaluations[key]["confusion_matrix"]),
        f"{category} vs Benign — Held-out Test",
        RESULTS_DIR / f"trustlab_independent_{category.lower()}_confusion_matrix.png"
    )

# Save Gini feature importance from this new model.
classifier = pipeline.named_steps["classifier"]
variance_filter = pipeline.named_steps["variance_filter"]
retained_features = np.asarray(FEATURES)[variance_filter.get_support()]

importance_df = pd.DataFrame({
    "feature": retained_features,
    "gini_importance": classifier.feature_importances_
}).sort_values("gini_importance", ascending=False)

importance_df.to_csv(
    RESULTS_DIR / "trustlab_independent_feature_importance.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(10, 8))
top_features = importance_df.head(20).sort_values("gini_importance")
ax.barh(top_features["feature"], top_features["gini_importance"])
ax.set_title("Independent TRUSTLab Model: Top 20 Gini Feature Importances")
ax.set_xlabel("Gini importance")
fig.tight_layout()
fig.savefig(
    RESULTS_DIR / "trustlab_independent_feature_importance_top20.png",
    dpi=200
)
plt.close(fig)

print("\nSaved experimental model:")
print(f"  {model_path}")
print(f"  {schema_path}")
print(f"  {threshold_path}")
print("\nSaved evaluation results in:")
print(f"  {RESULTS_DIR}")
print("\nCOMPLETED. The original live detector artifacts were not changed.")
