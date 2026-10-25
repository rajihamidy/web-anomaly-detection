from pathlib import Path
from collections import Counter
import gzip
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
ROOT = Path("datasets/TRUSTLab_merged")
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")

MODEL_PATH = MODEL_DIR / "trustlab_rf_pipeline.joblib"
SCHEMA_PATH = MODEL_DIR / "trustlab_feature_schema.json"
THRESHOLD_PATH = MODEL_DIR / "trustlab_threshold.json"
METRICS_PATH = RESULTS_DIR / "trustlab_evaluation.json"

SAMPLE_FRACTION = 0.10
RANDOM_STATE = 42

EXCLUDED_FILES = {"PortScan.csv.gz"}
EXCLUDED_COLUMNS = {
    "Label",
    "Src IP",
    "Dst IP",
    "Timestamp",
    "CWE Flag Count",
    "CWR Flag Cnt",
    "Source File",
}

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Do not overwrite the existing web-attack model.
assert MODEL_PATH.name != "web_attack_detection_pipeline.joblib"
assert THRESHOLD_PATH.name != "detection_threshold.json"

files = sorted(
    p for p in ROOT.rglob("*.csv.gz")
    if p.name not in EXCLUDED_FILES
)

if not files:
    raise FileNotFoundError(
        f"No valid TRUSTLab gzip files found under {ROOT.resolve()}"
    )

for path in files:
    if not path.is_file():
        raise FileNotFoundError(path)

print("Valid files to use:", len(files))
print("Sampling fraction:", SAMPLE_FRACTION)

# --------------------------------------------------
# STEP 1: FIND COMMON COLUMNS
# --------------------------------------------------
print("\nInspecting file headers...")

headers = []
for path in files:
    header = pd.read_csv(
        path, compression="gzip", nrows=0
    ).columns.tolist()
    headers.append(header)

common_set = set(headers[0])
for header in headers[1:]:
    common_set.intersection_update(header)

# Preserve the first file's column order.
common_columns = [
    col for col in headers[0]
    if col in common_set
]

if "Label" not in common_columns:
    raise ValueError("The common schema does not contain Label.")

feature_candidates = [
    col for col in common_columns
    if col not in EXCLUDED_COLUMNS
]

if not feature_candidates:
    raise ValueError("No common candidate features were found.")

print("Common columns, including Label:", len(common_columns))
print("Candidate features before numeric checks:", len(feature_candidates))

# --------------------------------------------------
# STEP 2: SAMPLE THE VALID DATA
# --------------------------------------------------
print("\nReading a reproducible sample...")

X_parts = []
y_parts = []
original_rows_scanned = 0
sampled_rows = 0
label_counts = Counter()
chunk_number = 0

for path in files:
    print(f"Processing: {path.name}")

    with gzip.open(path, "rb") as stream:
        for chunk in pd.read_csv(
            stream,
            chunksize=100_000,
            low_memory=False,
        ):
            original_rows_scanned += len(chunk)

            labels = (
                chunk["Label"]
                .astype("string")
                .str.strip()
                .str.lower()
            )

            valid_label = labels.notna() & labels.ne("")
            chunk = chunk.loc[valid_label].copy()
            labels = labels.loc[valid_label]

            if chunk.empty:
                continue

            # Deterministic random sampling within each chunk.
            sample = chunk.sample(
                frac=SAMPLE_FRACTION,
                random_state=RANDOM_STATE + chunk_number,
            )
            chunk_number += 1

            if sample.empty:
                continue

            sample_labels = (
                sample["Label"]
                .astype("string")
                .str.strip()
                .str.lower()
            )

            # Binary target: benign=0; all other labels=1.
            y_sample = (
                sample_labels.ne("benign")
                .astype("int8")
            )

            X_sample = sample[feature_candidates].apply(
                pd.to_numeric, errors="coerce"
            )

            X_sample = X_sample.replace(
                [np.inf, -np.inf], np.nan
            )

            X_parts.append(X_sample)
            y_parts.append(y_sample.reset_index(drop=True))

            sampled_rows += len(sample)
            label_counts.update(
                sample_labels.value_counts().to_dict()
            )

if not X_parts:
    raise ValueError("No sample rows were loaded.")

X = pd.concat(X_parts, ignore_index=True)
y = pd.concat(y_parts, ignore_index=True)

del X_parts, y_parts

# --------------------------------------------------
# STEP 3: VALIDATE FEATURES
# --------------------------------------------------
print("\nChecking the sampled feature matrix...")

# Remove columns with no usable numerical values.
all_missing = X.columns[X.isna().all()].tolist()
X.drop(columns=all_missing, inplace=True)

# Remove constant columns.
constant_features = [
    col for col in X.columns
    if X[col].nunique(dropna=True) <= 1
]
X.drop(columns=constant_features, inplace=True)

if X.shape[1] == 0:
    raise ValueError("No usable features remain after validation.")

if y.nunique() != 2:
    raise ValueError(
        f"Expected both binary classes; found {y.value_counts().to_dict()}"
    )

print("Original rows scanned:", f"{original_rows_scanned:,}")
print("Sampled rows:", f"{len(X):,}")
print("Usable features:", X.shape[1])
print("All-missing features removed:", all_missing)
print("Constant features removed:", constant_features)
print("Binary class counts:", y.value_counts().sort_index().to_dict())

print("\nSampled original-label counts:")
for label, count in sorted(label_counts.items()):
    print(f"  {label}: {count:,}")

# --------------------------------------------------
# STEP 4: STRATIFIED TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y,
)

X_train, X_val, y_train, y_val = train_test_split(
    X_trainval,
    y_trainval,
    test_size=0.125,
    random_state=RANDOM_STATE,
    stratify=y_trainval,
)

print("\nSplit sizes:")
print("Training:", f"{len(X_train):,}")
print("Validation:", f"{len(X_val):,}")
print("Testing:", f"{len(X_test):,}")

# --------------------------------------------------
# STEP 5: TRAIN A SEPARATE RANDOM FOREST
# --------------------------------------------------
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("variance_filter", VarianceThreshold(threshold=0.0)),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=24,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )),
])

print("\nTraining Random Forest. This may take some time...")
pipeline.fit(X_train, y_train)

# --------------------------------------------------
# STEP 6: TUNE THRESHOLD ON VALIDATION ONLY
# --------------------------------------------------
val_prob = pipeline.predict_proba(X_val)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_val, val_prob
)

if len(thresholds) == 0:
    raise RuntimeError("Could not derive validation thresholds.")

denominator = precision[:-1] + recall[:-1]
f1_values = np.divide(
    2 * precision[:-1] * recall[:-1],
    denominator,
    out=np.zeros_like(denominator),
    where=denominator != 0,
)

best_index = int(np.argmax(f1_values))
best_threshold = float(thresholds[best_index])
validation_best_f1 = float(f1_values[best_index])

print("\nSelected threshold:", round(best_threshold, 6))
print("Best validation F1:", round(validation_best_f1, 6))

# --------------------------------------------------
# STEP 7: FINAL EVALUATION ON UNTOUCHED TEST DATA
# --------------------------------------------------
test_prob = pipeline.predict_proba(X_test)[:, 1]
test_pred_050 = (test_prob >= 0.50).astype("int8")
test_pred_tuned = (
    test_prob >= best_threshold
).astype("int8")

def calculate_metrics(y_true, y_pred, probabilities):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "average_precision": float(
            average_precision_score(y_true, probabilities)
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist(),
    }

baseline_metrics = calculate_metrics(
    y_test, test_pred_050, test_prob
)

tuned_metrics = calculate_metrics(
    y_test, test_pred_tuned, test_prob
)

print("\n========== TEST RESULTS: THRESHOLD 0.50 ==========")
print(json.dumps(baseline_metrics, indent=2))

print("\n========== TEST RESULTS: TUNED THRESHOLD ==========")
print(json.dumps(tuned_metrics, indent=2))

print("\nClassification report at tuned threshold:")
print(classification_report(
    y_test,
    test_pred_tuned,
    labels=[0, 1],
    target_names=["Benign", "Attack"],
    zero_division=0,
))

# --------------------------------------------------
# STEP 8: SAVE NEW MODEL AND METADATA
# --------------------------------------------------
joblib.dump(pipeline, MODEL_PATH)

schema = {
    "dataset": "TRUSTLab",
    "valid_files_used": [str(p) for p in files],
    "excluded_files": ["PortScan.csv.gz"],
    "sample_fraction_per_chunk": SAMPLE_FRACTION,
    "sampled_rows": int(len(X)),
    "original_rows_scanned": int(original_rows_scanned),
    "label_mapping": {
        "benign": 0,
        "all_other_nonempty_labels": 1,
    },
    "input_features": X.columns.tolist(),
    "excluded_columns": sorted(EXCLUDED_COLUMNS),
    "all_missing_features_removed": all_missing,
    "constant_features_removed": constant_features,
    "random_state": RANDOM_STATE,
    "split": {
        "training_rows": int(len(X_train)),
        "validation_rows": int(len(X_val)),
        "testing_rows": int(len(X_test)),
    },
    "limitations": [
        "PortScan excluded because its gzip file is corrupted.",
        "Initial model uses a reproducible 10% sample, not all valid rows.",
        "Random row splitting may not prevent related-flow leakage.",
        "This binary model is not automatically compatible with the existing live detector.",
    ],
}

with open(SCHEMA_PATH, "w", encoding="utf-8") as f:
    json.dump(schema, f, indent=2)

threshold_info = {
    "threshold": best_threshold,
    "selection_method": "Maximum F1 on validation set",
    "validation_best_f1": validation_best_f1,
    "test_metrics_at_threshold_0.50": baseline_metrics,
    "test_metrics_at_tuned_threshold": tuned_metrics,
}

with open(THRESHOLD_PATH, "w", encoding="utf-8") as f:
    json.dump(threshold_info, f, indent=2)

evaluation = {
    "dataset": "TRUSTLab",
    "sampled_rows": int(len(X)),
    "feature_count": int(X.shape[1]),
    "threshold": best_threshold,
    "baseline_threshold_0.50": baseline_metrics,
    "tuned_threshold": tuned_metrics,
}

with open(METRICS_PATH, "w", encoding="utf-8") as f:
    json.dump(evaluation, f, indent=2)

print("\n========== SAVED ARTIFACTS ==========")
print("Model:", MODEL_PATH.resolve())
print("Feature schema:", SCHEMA_PATH.resolve())
print("Threshold:", THRESHOLD_PATH.resolve())
print("Evaluation:", METRICS_PATH.resolve())
print("\nTraining and evaluation completed.")
