"""
ATTACK VALIDATION
=================

Validates the trained web attack detection model against labelled
CIC-IDS-2017 / CIC-IDS-2018 datasets.

Supports:
    --dataset <labelled CIC CSV>
    --live <CICFlowMeter live CSV>

For labelled datasets:
    BENIGN  -> 0 (Normal)
    Anything else -> 1 (Attack)

The model itself remains unchanged.
"""

import argparse
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore")


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_MODEL = os.path.join(
    BASE_DIR,
    "models",
    "web_attack_detection_pipeline.joblib"
)

DEFAULT_THRESHOLD = 0.13


# ============================================================
# DISPLAY
# ============================================================

def banner(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(model_path):

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found:\n{model_path}"
        )

    print(f"Loading model: {model_path}")

    pipeline = joblib.load(model_path)

    print(f"Model loaded successfully.")

    # Determine expected features
    expected_features = None

    if hasattr(pipeline, "feature_names_in_"):
        expected_features = list(pipeline.feature_names_in_)

    elif hasattr(pipeline, "named_steps"):

        for _, step in pipeline.named_steps.items():

            if hasattr(step, "feature_names_in_"):
                expected_features = list(step.feature_names_in_)
                break

    if expected_features is None:
        print("Expected features: determined by pipeline")
    else:
        print(f"Expected input features: {len(expected_features)}")

    return pipeline, expected_features


# ============================================================
# NORMALIZE COLUMN NAMES
# ============================================================

def normalize_columns(df):

    df = df.copy()

    df.columns = (
        df.columns
        .astype(str)
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
    )

    return df


# ============================================================
# FIND LABEL COLUMN
# ============================================================

def find_label_column(df):

    candidates = [
        "Label",
        "label",
        "LABEL",
        "Attack",
        "attack",
        "Class",
        "class",
        "Target",
        "target"
    ]

    # Exact match first
    for candidate in candidates:
        if candidate in df.columns:
            return candidate

    # Case-insensitive match
    lower_map = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    for candidate in candidates:

        key = candidate.lower()

        if key in lower_map:
            return lower_map[key]

    return None


# ============================================================
# CLEAN CIC LABELS
# ============================================================

def convert_labels(series):

    labels = (
        series
        .astype(str)
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
    )

    # Remove empty/null-like labels
    invalid_values = {
        "",
        "nan",
        "none",
        "null",
        "na",
        "n/a"
    }

    valid_mask = ~labels.str.lower().isin(invalid_values)

    labels = labels[valid_mask]

    if len(labels) == 0:
        raise ValueError(
            "The Label column contains no usable labels."
        )

    # --------------------------------------------------------
    # Numeric labels
    # --------------------------------------------------------

    numeric = pd.to_numeric(labels, errors="coerce")

    if numeric.notna().all():

        unique = sorted(numeric.unique())

        if set(unique).issubset({0, 1}):

            y = numeric.astype(int)

            return y, labels

    # --------------------------------------------------------
    # Standard CIC IDS labels
    # --------------------------------------------------------

    normalized = labels.str.upper().str.strip()

    y = (normalized != "BENIGN").astype(int)

    return y, labels


# ============================================================
# PREPARE FEATURES
# ============================================================

def prepare_features(df, expected_features):

    df = df.copy()

    if expected_features is None:

        # Remove obvious non-feature columns
        excluded = {
            "Label",
            "label",
            "Attack",
            "attack",
            "Class",
            "class",
            "Target",
            "target"
        }

        features = [
            c for c in df.columns
            if c not in excluded
        ]

        return df[features]

    missing = [
        feature
        for feature in expected_features
        if feature not in df.columns
    ]

    if missing:

        print()
        print("Missing model features:")
        for feature in missing:
            print(f"  - {feature}")

        raise ValueError(
            f"{len(missing)} model features are missing from the dataset."
        )

    return df[expected_features]


# ============================================================
# CLEAN NUMERIC FEATURES
# ============================================================

def clean_features(X):

    X = X.copy()

    # CICFlowMeter/CIC datasets sometimes contain infinity
    X = X.replace([np.inf, -np.inf], np.nan)

    # Convert all possible values to numeric
    for column in X.columns:

        if not pd.api.types.is_numeric_dtype(X[column]):

            X[column] = pd.to_numeric(
                X[column],
                errors="coerce"
            )

    # Replace missing values
    X = X.fillna(0)

    return X


# ============================================================
# GET ATTACK PROBABILITY
# ============================================================

def get_attack_probability(model, X):

    if not hasattr(model, "predict_proba"):

        predictions = model.predict(X)

        return predictions.astype(float)

    probabilities = model.predict_proba(X)

    classes = getattr(model, "classes_", None)

    if classes is None:

        if probabilities.shape[1] >= 2:
            return probabilities[:, 1]

        return probabilities[:, 0]

    # Find class 1
    class_indices = np.where(classes == 1)[0]

    if len(class_indices) > 0:

        return probabilities[:, class_indices[0]]

    # Fallback
    if probabilities.shape[1] >= 2:
        return probabilities[:, 1]

    return probabilities[:, 0]


# ============================================================
# VALIDATE LABELLED DATASET
# ============================================================

def validate_labelled(dataset, model_path, threshold):

    banner("ATTACK VALIDATION AGAINST LABELLED DATASET")

    if not os.path.exists(dataset):
        raise FileNotFoundError(
            f"Dataset not found:\n{dataset}"
        )

    print(f"Dataset: {dataset}")

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    print()
    print("Loading dataset...")

    df = pd.read_csv(
        dataset,
        low_memory=False
    )

    df = normalize_columns(df)

    print(f"Rows loaded    : {len(df):,}")
    print(f"Columns loaded : {len(df.columns)}")

    # --------------------------------------------------------
    # Label
    # --------------------------------------------------------

    label_column = find_label_column(df)

    if label_column is None:

        print()
        print("Available columns:")
        for column in df.columns:
            print(f"  {column}")

        raise ValueError(
            "No recognised ground-truth label column was found."
        )

    print(f"Label column   : {label_column}")

    original_labels = (
        df[label_column]
        .astype(str)
        .str.strip()
    )

    print()
    print("Ground-truth label distribution:")

    counts = original_labels.value_counts()

    for label, count in counts.items():

        print(
            f"  {label:<30} {count:,}"
        )

    # --------------------------------------------------------
    # Convert labels
    # --------------------------------------------------------

    y_series, cleaned_labels = convert_labels(
        df[label_column]
    )

    # Keep only rows that produced valid labels
    valid_indices = y_series.index

    df = df.loc[valid_indices].copy()

    y_true = y_series.values

    # --------------------------------------------------------
    # Features
    # --------------------------------------------------------

    pipeline, expected_features = load_model(
        model_path
    )

    X = prepare_features(
        df,
        expected_features
    )

    X = clean_features(X)

    print()
    print(f"Features supplied: {X.shape[1]:,}")

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    print()
    print("Running model predictions...")

    attack_probability = get_attack_probability(
        pipeline,
        X
    )

    y_pred = (
        attack_probability >= threshold
    ).astype(int)

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    banner("VALIDATION RESULTS")

    print(f"Dataset             : {os.path.basename(dataset)}")
    print(f"Rows evaluated      : {len(y_true):,}")
    print(f"Features supplied   : {X.shape[1]}")
    print(f"Detection threshold : {threshold:.4f}")

    print()
    print("Ground Truth")
    print("-" * 40)

    normal_count = int((y_true == 0).sum())
    attack_count = int((y_true == 1).sum())

    print(f"Normal flows        : {normal_count:,}")
    print(f"Attack flows        : {attack_count:,}")

    print()
    print("Predictions")
    print("-" * 40)

    predicted_normal = int((y_pred == 0).sum())
    predicted_attack = int((y_pred == 1).sum())

    print(f"Predicted normal    : {predicted_normal:,}")
    print(f"Predicted attack    : {predicted_attack:,}")

    print()
    print("Classification Metrics")
    print("-" * 40)

    print(f"Accuracy            : {accuracy:.4f}")
    print(f"Precision           : {precision:.4f}")
    print(f"Recall              : {recall:.4f}")
    print(f"F1-score            : {f1:.4f}")

    print()
    print("Confusion Matrix")
    print("-" * 40)

    print(f"TN = {tn:,}")
    print(f"FP = {fp:,}")
    print(f"FN = {fn:,}")
    print(f"TP = {tp:,}")

    print()
    print("Detailed Classification Report")
    print("-" * 40)

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=[
                "NORMAL",
                "ATTACK"
            ],
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # Attack probability statistics
    # --------------------------------------------------------

    print()
    print("Attack Probability Statistics")
    print("-" * 40)

    print(
        f"Minimum : {attack_probability.min():.4f}"
    )

    print(
        f"Maximum : {attack_probability.max():.4f}"
    )

    print(
        f"Mean    : {attack_probability.mean():.4f}"
    )

    print(
        f"Median  : {np.median(attack_probability):.4f}"
    )

    # --------------------------------------------------------
    # Save validation results
    # --------------------------------------------------------

    results_dir = os.path.join(
        BASE_DIR,
        "results"
    )

    os.makedirs(
        results_dir,
        exist_ok=True
    )

    output_file = os.path.join(
        results_dir,
        "attack_validation_results.csv"
    )

    result_df = df.copy()

    result_df["GroundTruth"] = y_true
    result_df["AttackProbability"] = attack_probability
    result_df["Prediction"] = y_pred

    result_df["Detection"] = np.where(
        y_pred == 1,
        "ATTACK",
        "NORMAL"
    )

    result_df.to_csv(
        output_file,
        index=False
    )

    print()
    print(f"Validation results saved to:")
    print(output_file)

    print()
    print("=" * 70)
    print("DATASET VALIDATION COMPLETED")
    print("=" * 70)


# ============================================================
# LIVE FLOW VALIDATION
# ============================================================

def validate_live(flow_file, model_path, threshold):

    banner("LIVE FLOW VALIDATION")

    if not os.path.exists(flow_file):

        raise FileNotFoundError(
            f"Flow file not found:\n{flow_file}"
        )

    print(
        "WARNING: Live CICFlowMeter captures do not contain "
        "ground-truth attack labels."
    )

    print()
    print(
        "This mode therefore does NOT calculate accuracy, "
        "precision, recall or F1."
    )

    print()
    print(
        "Use --dataset for supervised validation against "
        "CIC-IDS-2017 or CIC-IDS-2018."
    )

    print()
    print(f"Live flow file: {flow_file}")

    # Import existing detector
    detector_path = os.path.join(
        BASE_DIR,
        "realtime",
        "realtime_detector.py"
    )

    if not os.path.exists(detector_path):

        raise FileNotFoundError(
            f"realtime_detector.py not found:\n{detector_path}"
        )

    print()
    print(
        "For live traffic, use realtime_detector.py directly."
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Validate the trained web attack detection model "
            "against labelled CIC-IDS datasets."
        )
    )

    parser.add_argument(
        "--dataset",
        type=str,
        help="Labelled CIC-IDS-2017/2018 CSV"
    )

    parser.add_argument(
        "--live",
        type=str,
        help="Live CICFlowMeter CSV"
    )

    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="Path to trained model"
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Attack probability threshold"
    )

    args = parser.parse_args()

    if args.dataset and args.live:

        parser.error(
            "Use either --dataset or --live, not both."
        )

    if not args.dataset and not args.live:

        parser.error(
            "Provide either --dataset or --live."
        )

    if not 0.0 <= args.threshold <= 1.0:

        parser.error(
            "--threshold must be between 0 and 1."
        )

    if args.dataset:

        validate_labelled(
            args.dataset,
            args.model,
            args.threshold
        )

        return

    if args.live:

        validate_live(
            args.live,
            args.model,
            args.threshold
        )

        return


if __name__ == "__main__":
    main()