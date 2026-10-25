import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)

ROOT = Path("datasets/TRUSTLab_merged")
MODEL_PATH = Path("models/trustlab_rf_pipeline.joblib")
SCHEMA_PATH = Path("models/trustlab_feature_schema.json")
THRESHOLD_PATH = Path("models/trustlab_threshold.json")
OUT = Path("results")
OUT.mkdir(parents=True, exist_ok=True)

MAX_PER_CLASS = 100_000
CHUNK_SIZE = 100_000
SEED = 42

with SCHEMA_PATH.open("r", encoding="utf-8") as f:
    schema = json.load(f)

features = schema["input_features"]
pipeline = joblib.load(MODEL_PATH)
classifier = pipeline.named_steps["classifier"]

# Read the saved threshold without modifying the artifact.
def find_threshold(obj):
    if isinstance(obj, dict):
        for key in (
            "threshold", "selected_threshold",
            "best_threshold", "decision_threshold"
        ):
            value = obj.get(key)
            if isinstance(value, (int, float)) and 0 < value < 1:
                return float(value)
        for value in obj.values():
            result = find_threshold(value)
            if result is not None:
                return result
    elif isinstance(obj, list):
        for value in obj:
            result = find_threshold(value)
            if result is not None:
                return result
    return None

threshold = None
if THRESHOLD_PATH.exists():
    with THRESHOLD_PATH.open("r", encoding="utf-8") as f:
        threshold = find_threshold(json.load(f))

if threshold is None:
    threshold = 0.5
    print("WARNING: Threshold not found in JSON; using 0.5.")

classes = list(classifier.classes_)
if 1 not in classes:
    raise ValueError(f"Expected attack class 1; found classes {classes}")

positive_index = classes.index(1)
rng = np.random.default_rng(SEED)


def sample_category(category, target_label):
    path = ROOT / category / f"{category}.csv.gz"
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    # Reservoir-style sampling with random keys gives a reproducible,
    # approximately uniform sample across the entire compressed file.
    reservoir = None
    rows_seen = 0

    for chunk in pd.read_csv(
        path, compression="gzip", chunksize=CHUNK_SIZE,
        low_memory=False
    ):
        missing = [f for f in features if f not in chunk.columns]
        if missing:
            raise ValueError(
                f"{category}: missing model features: {missing}"
            )

        X = chunk[features].copy()
        for col in features:
            X[col] = pd.to_numeric(X[col], errors="coerce")

        X = X.replace([np.inf, -np.inf], np.nan)
        keys = rng.random(len(X))
        X["__sample_key__"] = keys
        rows_seen += len(X)

        if reservoir is None:
            reservoir = X
        else:
            reservoir = pd.concat(
                [reservoir, X], ignore_index=True
            )

        if len(reservoir) > MAX_PER_CLASS:
            reservoir = reservoir.nsmallest(
                MAX_PER_CLASS, "__sample_key__"
            ).reset_index(drop=True)

    if reservoir is None or reservoir.empty:
        raise ValueError(f"No rows found for category {category}")

    reservoir = reservoir.drop(columns="__sample_key__")
    print(
        f"{category}: scanned {rows_seen:,} rows; "
        f"sampled {len(reservoir):,}"
    )

    y = np.full(len(reservoir), target_label, dtype=int)
    return reservoir[features], y


print("Loading and sampling categories...")
X_benign, y_benign = sample_category("Benign", 0)

results = []
reports = {}

for attack_category in ["API", "WebBased"]:
    X_attack, y_attack = sample_category(attack_category, 1)

    X_eval = pd.concat(
        [X_benign, X_attack], ignore_index=True
    )
    y_true = np.concatenate([y_benign, y_attack])

    probabilities = pipeline.predict_proba(X_eval)[:, positive_index]
    y_pred = (probabilities >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "category": attack_category,
        "benign_rows": int(len(y_benign)),
        "attack_rows": int(len(y_attack)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(
            y_true, y_pred, zero_division=0
        )),
        "recall": float(recall_score(
            y_true, y_pred, zero_division=0
        )),
        "f1": float(f1_score(
            y_true, y_pred, zero_division=0
        )),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(
            average_precision_score(y_true, probabilities)
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }
    results.append(metrics)

    reports[attack_category] = classification_report(
        y_true, y_pred,
        labels=[0, 1],
        target_names=["Benign", "Attack"],
        output_dict=True,
        zero_division=0
    )

    print(f"\n{'=' * 60}")
    print(f"{attack_category} vs Benign")
    print(f"Threshold: {threshold:.6f}")
    for key, value in metrics.items():
        if key not in ("category", "threshold"):
            print(f"{key}: {value}")
    print("\nClassification report:")
    print(classification_report(
        y_true, y_pred,
        labels=[0, 1],
        target_names=["Benign", "Attack"],
        zero_division=0
    ))
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(cm)

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(cm)
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Benign", "Attack"],
        yticklabels=["Benign", "Attack"],
        xlabel="Predicted class",
        ylabel="Actual class",
        title=f"TRUSTLab: {attack_category} vs Benign"
    )
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{cm[i, j]:,}",
                ha="center", va="center"
            )
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(
        OUT / f"trustlab_{attack_category.lower()}_confusion_matrix.png",
        dpi=300, bbox_inches="tight"
    )
    plt.close(fig)

metrics_path = OUT / "trustlab_category_evaluation.csv"
pd.DataFrame(results).to_csv(metrics_path, index=False)

report_path = OUT / "trustlab_category_classification_reports.json"
with report_path.open("w", encoding="utf-8") as f:
    json.dump(reports, f, indent=2)

print("\nEvaluation files saved:")
print(metrics_path.resolve())
print(report_path.resolve())
print((OUT / "trustlab_api_confusion_matrix.png").resolve())
print((OUT / "trustlab_webbased_confusion_matrix.png").resolve())
print("\nIMPORTANT: These are category-specific diagnostics.")
print("They are not independent test results because training-row")
print("overlap with the original dataset files has not been excluded.")
