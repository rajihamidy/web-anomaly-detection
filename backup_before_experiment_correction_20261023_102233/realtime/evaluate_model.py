"""
======================================================================
PROPER MODEL EVALUATION
======================================================================

Master's Project:
ANOMALY DETECTION IN WEB APPLICATION TRAFFIC FOR REAL-TIME
CYBERATTACK DETECTION

This script evaluates the trained model ONLY on an independent
20% stratified test split.

IMPORTANT:
The test data must not be used for model training.
"""

import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


# ======================================================================
# PATHS
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "web_attack_detection_pipeline.joblib"
)

FEATURES_PATH = (
    PROJECT_ROOT
    / "models"
    / "model_features.json"
)

FEATURE_DATA_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "prepared"
    / "CIC_IDS_2017_features.csv"
)

LABEL_DATA_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "prepared"
    / "CIC_IDS_2017_labels.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "models"
    / "evaluation_metrics.json"
)


# ======================================================================
# MAIN EVALUATION
# ======================================================================

def evaluate_model():

    print()
    print("=" * 70)
    print("PROPER MODEL EVALUATION")
    print("=" * 70)

    # --------------------------------------------------------------
    # Load model
    # --------------------------------------------------------------

    print()
    print("Loading trained model...")

    pipeline = joblib.load(MODEL_PATH)

    print()
    print("Model:")
    print(type(pipeline).__name__)

    print()
    print("Number of input features:")
    print(pipeline.n_features_in_)

    print()
    print("Classes:")
    print(pipeline.classes_)

    # --------------------------------------------------------------
    # Load prepared features
    # --------------------------------------------------------------

    print()
    print("Loading prepared CIC-IDS-2017 features...")

    X = pd.read_csv(
        FEATURE_DATA_PATH
    )

    print()
    print("Features loaded:")
    print(f"Rows: {len(X):,}")
    print(f"Columns: {X.shape[1]}")

    # --------------------------------------------------------------
    # Load labels
    # --------------------------------------------------------------

    print()
    print("Loading labels...")

    labels_df = pd.read_csv(
        LABEL_DATA_PATH
    )

    print()
    print("Labels loaded:")
    print(f"Rows: {len(labels_df):,}")
    print(f"Columns: {labels_df.shape[1]}")

    # --------------------------------------------------------------
    # Locate label column
    # --------------------------------------------------------------

    if "Binary_Label" in labels_df.columns:

        y = labels_df["Binary_Label"]

    elif "Label" in labels_df.columns:

        y = (
            labels_df["Label"]
            .astype(str)
            .str.strip()
            .str.upper()
            .map(
                lambda value:
                0
                if value in {
                    "BENIGN",
                    "NORMAL",
                    "NORMAL/BENIGN"
                }
                else 1
            )
        )

    else:

        raise RuntimeError(
            "No Binary_Label or Label column found."
        )

    # --------------------------------------------------------------
    # Normalize labels
    # --------------------------------------------------------------

    if y.dtype == object:

        y = (
            y.astype(str)
            .str.strip()
            .str.upper()
            .map(
                {
                    "NORMAL": 0,
                    "BENIGN": 0,
                    "NORMAL/BENIGN": 0,
                    "ATTACK": 1
                }
            )
        )

    y = pd.to_numeric(
        y,
        errors="coerce"
    )

    # Remove invalid labels
    valid = y.notna()

    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].astype(int).reset_index(drop=True)

    # --------------------------------------------------------------
    # Verify dimensions
    # --------------------------------------------------------------

    if len(X) != len(y):

        raise RuntimeError(
            "Feature and label row counts do not match."
        )

    expected_features = pipeline.n_features_in_

    if X.shape[1] != expected_features:

        print()
        print("WARNING:")
        print(
            f"Dataset contains {X.shape[1]} features."
        )

        print(
            f"Model expects {expected_features} features."
        )

        # Load exact model feature list
        with open(
            FEATURES_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        expected_columns = metadata["input_features"]

        X = X.reindex(
            columns=expected_columns
        )

    # --------------------------------------------------------------
    # Clean numerical data
    # --------------------------------------------------------------

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    for column in X.columns:

        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    # --------------------------------------------------------------
    # Display class distribution
    # --------------------------------------------------------------

    print()
    print("Full dataset class distribution:")

    print(
        y.map(
            {
                0: "NORMAL",
                1: "ATTACK"
            }
        ).value_counts()
    )

    # --------------------------------------------------------------
    # IMPORTANT:
    # Recreate the same split used during training
    # --------------------------------------------------------------

    print()
    print("Creating independent test set...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42
    )

    print()
    print("Training portion:")
    print(f"Rows: {len(X_train):,}")

    print()
    print("Independent test portion:")
    print(f"Rows: {len(X_test):,}")

    print()
    print("Test-set class distribution:")

    print(
        y_test.map(
            {
                0: "NORMAL",
                1: "ATTACK"
            }
        ).value_counts()
    )

    # --------------------------------------------------------------
    # Prediction
    # --------------------------------------------------------------

    print()
    print("Generating predictions on TEST SET...")
    print("This may take some time.")

    predictions = pipeline.predict(
        X_test
    )

    probabilities = pipeline.predict_proba(
        X_test
    )

    # --------------------------------------------------------------
    # Determine attack probability
    # --------------------------------------------------------------

    classes = list(
        pipeline.classes_
    )

    if 1 in classes:

        attack_index = classes.index(1)

        attack_probability = (
            probabilities[:, attack_index]
        )

    else:

        attack_probability = np.zeros(
            len(X_test)
        )

    # --------------------------------------------------------------
    # Metrics
    # --------------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        attack_probability
    )

    cm = confusion_matrix(
        y_test,
        predictions
    )

    # --------------------------------------------------------------
    # Display results
    # --------------------------------------------------------------

    print()
    print("=" * 70)
    print("INDEPENDENT TEST-SET PERFORMANCE")
    print("=" * 70)

    print()
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")

    # --------------------------------------------------------------
    # Classification report
    # --------------------------------------------------------------

    print()
    print("=" * 70)
    print("CLASSIFICATION REPORT")
    print("=" * 70)

    report = classification_report(
        y_test,
        predictions,
        target_names=[
            "NORMAL",
            "ATTACK"
        ],
        digits=4,
        zero_division=0
    )

    print(report)

    # --------------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------------

    print("=" * 70)
    print("CONFUSION MATRIX")
    print("=" * 70)

    print()
    print("                 Predicted")
    print("              Normal  Attack")
    print(
        f"Actual Normal "
        f"{cm[0,0]:8d} "
        f"{cm[0,1]:8d}"
    )

    print(
        f"Actual Attack "
        f"{cm[1,0]:8d} "
        f"{cm[1,1]:8d}"
    )

    # --------------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------------

    metrics = {

        "evaluation_type":
            "Independent 20% stratified test set",

        "dataset":
            "CIC-IDS-2017",

        "test_size":
            0.20,

        "random_state":
            42,

        "test_rows":
            int(len(X_test)),

        "accuracy":
            float(accuracy),

        "precision":
            float(precision),

        "recall":
            float(recall),

        "f1_score":
            float(f1),

        "roc_auc":
            float(roc_auc),

        "confusion_matrix":
            cm.tolist(),

        "class_mapping": {
            "0": "NORMAL/BENIGN",
            "1": "ATTACK"
        }
    }

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print()
    print("Evaluation metrics saved to:")
    print(OUTPUT_PATH)

    print()
    print("=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    evaluate_model()