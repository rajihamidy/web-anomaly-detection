"""
======================================================================
WEB APPLICATION TRAFFIC ANOMALY DETECTION
======================================================================

Master's Project:
ANOMALY DETECTION IN WEB APPLICATION TRAFFIC FOR REAL-TIME
CYBERATTACK DETECTION

Purpose
-------
This module:

1. Discovers CIC-IDS-2017 and CIC-IDS-2018 datasets.
2. Loads only datasets containing a Label column.
3. Removes non-ML identifier columns.
4. Ensures all datasets use the same 78 CICFlowMeter features.
5. Converts all features to numeric.
6. Handles NaN and infinite values.
7. Performs a stratified train/test split.
8. Trains a Random Forest classifier.
9. Saves the COMPLETE preprocessing + ML pipeline.
10. Saves feature metadata for real-time detection.

IMPORTANT
---------
The live CICFlowMeter captures are NOT used to train the model.

Training data:
    CIC-IDS-2017
    CIC-IDS-2018

Live data:
    Wireshark/tshark
    CICFlowMeter
    realtime detection

The saved pipeline can later be used by the real-time detector.
======================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import gc
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import RandomForestClassifier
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
# PROJECT PATHS
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASETS_DIR = PROJECT_ROOT / "datasets"

CIC_2017_DIR = DATASETS_DIR / "CIC-IDS-2017"
CIC_2018_DIR = DATASETS_DIR / "CIC-IDS-2018"

MODELS_DIR = PROJECT_ROOT / "models"

PIPELINE_PATH = MODELS_DIR / "web_attack_detection_pipeline.joblib"

MODEL_PATH = MODELS_DIR / "random_forest_model.pkl"

FEATURES_PATH = MODELS_DIR / "model_features.json"

METRICS_PATH = MODELS_DIR / "model_metrics.json"


# ======================================================================
# PROJECT INFORMATION
# ======================================================================

PROJECT_TITLE = (
    "ANOMALY DETECTION IN WEB APPLICATION TRAFFIC "
    "FOR REAL-TIME CYBERATTACK DETECTION"
)


# ======================================================================
# IDENTIFIER COLUMNS
# ======================================================================

IDENTIFIER_COLUMNS = [
    "Flow ID",
    "Src IP",
    "Dst IP",
    "Timestamp",
]


# ======================================================================
# EXPECTED CICFLOWMETER FEATURES
# ======================================================================
#
# CIC-IDS-2017 contains 78 ML features after removing:
#
#   Flow ID
#   Source IP
#   Destination IP
#   Timestamp
#   Label
#
# We define the canonical feature list explicitly so that:
#
# CIC-IDS-2017
# CIC-IDS-2018
# CICFlowMeter live captures
#
# all use the same feature ordering.
#
# ======================================================================

EXPECTED_FEATURES = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",
    "Fwd PSH Flags",
    "Bwd PSH Flags",
    "Fwd URG Flags",
    "Bwd URG Flags",
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd Packets/s",
    "Bwd Packets/s",
    "Min Packet Length",
    "Max Packet Length",
    "Packet Length Mean",
    "Packet Length Std",
    "Packet Length Variance",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
    "CWE Flag Count",
    "ECE Flag Count",
    "Down/Up Ratio",
    "Average Packet Size",
    "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
    "Subflow Fwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Packets",
    "Subflow Bwd Bytes",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    "act_data_pkt_fwd",
    "min_seg_size_forward",
    "Active Mean",
    "Active Std",
    "Active Max",
    "Active Min",
    "Idle Mean",
    "Idle Std",
    "Idle Max",
    "Idle Min",
]


# ======================================================================
# DATASET DISCOVERY
# ======================================================================

def discover_training_datasets():
    """
    Discover only the original CIC-IDS training CSV files.

    We deliberately exclude:

        datasets/prepared/*

    because those files may already contain processed features and
    additional metadata columns.

    We also exclude:

        flows/*

    because live CICFlowMeter captures are for real-time testing,
    not model training.
    """

    datasets = []

    if CIC_2017_DIR.exists():

        datasets.extend(
            sorted(CIC_2017_DIR.glob("*.csv"))
        )

    if CIC_2018_DIR.exists():

        datasets.extend(
            sorted(CIC_2018_DIR.glob("*.csv"))
        )

    return datasets


# ======================================================================
# PRINT DATASET LIST
# ======================================================================

def print_dataset_list(datasets):

    print()
    print("#" * 70)
    print("DISCOVERED TRAINING DATASETS")
    print("#" * 70)

    for path in datasets:
        print(f"  {path}")

    print()


# ======================================================================
# NORMALIZE COLUMN NAMES
# ======================================================================

def normalize_column_names(df):
    """
    Normalize CICFlowMeter column names.

    CIC datasets sometimes contain leading/trailing spaces.
    """

    df = df.copy()

    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
    )

    return df


# ======================================================================
# LOAD ONE DATASET
# ======================================================================

def load_dataset(csv_path):
    """
    Load and prepare one CIC dataset.

    Returns:
        X
        y
    """

    print()
    print("=" * 70)
    print("Loading dataset:")
    print(csv_path)
    print("=" * 70)

    df = pd.read_csv(csv_path)

    df = normalize_column_names(df)

    print(f"Rows    : {len(df):,}")
    print(f"Columns : {df.shape[1]}")

    # --------------------------------------------------------------
    # Validate label
    # --------------------------------------------------------------

    if "Label" not in df.columns:

        print()
        print("WARNING:")
        print("Dataset does not contain a 'Label' column.")
        print("Skipping this file.")

        return None, None

    # --------------------------------------------------------------
    # Remove completely empty columns
    # --------------------------------------------------------------

    empty_columns = [
        column
        for column in df.columns
        if df[column].isna().all()
    ]

    if empty_columns:

        print()
        print("Removing completely empty features:")

        for column in empty_columns:
            print(f"  - {column}")

        df = df.drop(
            columns=empty_columns
        )

    # --------------------------------------------------------------
    # Create binary label
    # --------------------------------------------------------------

    y = (
        df["Label"]
        .astype(str)
        .str.strip()
        .str.upper()
        .apply(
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

    # --------------------------------------------------------------
    # Remove identifiers and target
    # --------------------------------------------------------------

    X = df.drop(
        columns=IDENTIFIER_COLUMNS + ["Label"],
        errors="ignore"
    )

    # --------------------------------------------------------------
    # Keep only canonical CICFlowMeter features
    # --------------------------------------------------------------

    missing_features = [
        feature
        for feature in EXPECTED_FEATURES
        if feature not in X.columns
    ]

    if missing_features:

        print()
        print("WARNING:")
        print(
            f"Dataset is missing "
            f"{len(missing_features)} expected features."
        )

        for feature in missing_features:
            print(f"  - {feature}")

        print(
            "\nMissing features will be created as NaN "
            "and handled by the imputer."
        )

    # --------------------------------------------------------------
    # Select features in EXACT order
    # --------------------------------------------------------------

    X = X.reindex(
        columns=EXPECTED_FEATURES
    )

    # --------------------------------------------------------------
    # Convert features to numeric
    # --------------------------------------------------------------

    for column in X.columns:

        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    # --------------------------------------------------------------
    # Replace infinite values
    # --------------------------------------------------------------

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    print()
    print(
        f"ML features created : {X.shape[1]}"
    )

    print(
        f"Rows retained       : {len(X):,}"
    )

    print()
    print("Class distribution:")

    print(
        y.map({
            0: "NORMAL/BENIGN",
            1: "ATTACK"
        }).value_counts()
    )

    return X, y


# ======================================================================
# LOAD ALL DATASETS
# ======================================================================

def load_all_training_data(datasets):
    """
    Load all valid datasets.

    The datasets are combined only after they have been aligned to
    the same 78 canonical features.
    """

    X_parts = []
    y_parts = []

    for csv_path in datasets:

        try:

            X, y = load_dataset(csv_path)

            if X is None or y is None:
                continue

            X_parts.append(X)
            y_parts.append(y)

            # Free temporary objects.
            gc.collect()

        except Exception as error:

            print()
            print("WARNING:")
            print("Could not process:")
            print(csv_path)
            print(f"Reason: {error}")
            print("Skipping this file.")

    if not X_parts:

        raise RuntimeError(
            "No valid labelled training datasets were found."
        )

    print()
    print("#" * 70)
    print("COMBINED TRAINING DATA")
    print("#" * 70)

    # --------------------------------------------------------------
    # IMPORTANT:
    #
    # We concatenate only 78 canonical features.
    # --------------------------------------------------------------

    X = pd.concat(
        X_parts,
        axis=0,
        ignore_index=True
    )

    y = pd.concat(
        y_parts,
        axis=0,
        ignore_index=True
    )

    print(
        f"Total rows     : {len(X):,}"
    )

    print(
        f"Total features : {X.shape[1]}"
    )

    print()
    print("Combined class distribution:")

    print(
        y.map({
            0: "NORMAL/BENIGN",
            1: "ATTACK"
        }).value_counts()
    )

    print()
    print("Detected classes:")
    print(
        sorted(y.unique().tolist())
    )

    return X, y


# ======================================================================
# CLEAN FEATURE MATRIX
# ======================================================================

def clean_feature_matrix(X):
    """
    Final numerical cleanup before train/test split.
    """

    X = X.copy()

    # Ensure exact feature order.
    X = X.reindex(
        columns=EXPECTED_FEATURES
    )

    # Numeric conversion.
    for column in X.columns:

        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    # Replace infinite values.
    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return X


# ======================================================================
# BUILD PREPROCESSING PIPELINE
# ======================================================================

def build_preprocessing_pipeline():
    """
    Build preprocessing pipeline.

    Pipeline:

        1. Median imputation
        2. Zero-variance filtering
        3. Standard scaling

    NOTE:
    The pipeline is fitted ONLY on the training data.
    """

    preprocessing_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "variance_filter",
            VarianceThreshold(
                threshold=0.0
            )
        ),

        (
            "scaler",
            StandardScaler()
        )
    ])

    return preprocessing_pipeline


# ======================================================================
# BUILD COMPLETE ML PIPELINE
# ======================================================================

def build_model_pipeline():
    """
    Create the complete ML pipeline.

    Raw 78 features
            |
            v
    Median Imputation
            |
            v
    Variance Filter
            |
            v
    StandardScaler
            |
            v
    Random Forest
            |
            v
    NORMAL / ATTACK
    """

    preprocessing_pipeline = (
        build_preprocessing_pipeline()
    )

    classifier = RandomForestClassifier(
        n_estimators=200,
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline([
        (
            "preprocessing",
            preprocessing_pipeline
        ),

        (
            "classifier",
            classifier
        )
    ])

    return pipeline


# ======================================================================
# TRAIN MODEL
# ======================================================================

def train_model(X_train, y_train):
    """
    Train complete preprocessing + Random Forest pipeline.
    """

    print()
    print("#" * 70)
    print("TRAINING RANDOM FOREST PIPELINE")
    print("#" * 70)

    print()
    print(
        f"Training samples: {len(X_train):,}"
    )

    print(
        f"Input features: {X_train.shape[1]}"
    )

    pipeline = build_model_pipeline()

    print()
    print("Pipeline:")
    print(
        pipeline
    )

    print()
    print("Training started...")
    print(
        "This may take several minutes depending "
        "on available RAM and CPU."
    )

    pipeline.fit(
        X_train,
        y_train
    )

    print()
    print("Training completed successfully.")

    return pipeline


# ======================================================================
# EVALUATE MODEL
# ======================================================================

def evaluate_model(pipeline, X_test, y_test):
    """
    Evaluate trained model.
    """

    print()
    print("#" * 70)
    print("MODEL EVALUATION")
    print("#" * 70)

    y_pred = pipeline.predict(
        X_test
    )

    # --------------------------------------------------------------
    # Probabilities
    # --------------------------------------------------------------

    y_probability = None

    if hasattr(
        pipeline,
        "predict_proba"
    ):

        probabilities = (
            pipeline.predict_proba(
                X_test
            )
        )

        if probabilities.shape[1] == 2:

            y_probability = (
                probabilities[:, 1]
            )

    # --------------------------------------------------------------
    # Metrics
    # --------------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    if y_probability is not None:

        auc = roc_auc_score(
            y_test,
            y_probability
        )

    else:

        auc = None

    # --------------------------------------------------------------
    # Print metrics
    # --------------------------------------------------------------

    print()
    print(
        f"Accuracy  : {accuracy:.4f}"
    )

    print(
        f"Precision : {precision:.4f}"
    )

    print(
        f"Recall    : {recall:.4f}"
    )

    print(
        f"F1-Score  : {f1:.4f}"
    )

    if auc is not None:

        print(
            f"ROC-AUC   : {auc:.4f}"
        )

    # --------------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    print()
    print("Confusion Matrix:")
    print(cm)

    # --------------------------------------------------------------
    # Classification report
    # --------------------------------------------------------------

    print()
    print("Classification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=[
                "NORMAL/BENIGN",
                "ATTACK"
            ],
            zero_division=0
        )
    )

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": (
            float(auc)
            if auc is not None
            else None
        ),
        "confusion_matrix": cm.tolist(),
    }

    return metrics


# ======================================================================
# SAVE COMPLETE PIPELINE
# ======================================================================

def save_complete_pipeline(pipeline):
    """
    Save the complete preprocessing + model pipeline.

    This is the PRIMARY file that should be loaded by the
    real-time detection system.
    """

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------------
    # Delete an existing zero-byte/corrupted pipeline.
    # --------------------------------------------------------------

    if PIPELINE_PATH.exists():

        print()
        print(
            f"Replacing existing pipeline:"
        )

        print(
            PIPELINE_PATH
        )

        PIPELINE_PATH.unlink()

    # --------------------------------------------------------------
    # Save pipeline.
    # --------------------------------------------------------------

    joblib.dump(
        pipeline,
        PIPELINE_PATH,
        compress=3
    )

    print()
    print(
        f"Complete pipeline saved:"
    )

    print(
        PIPELINE_PATH
    )

    print(
        f"Pipeline size: "
        f"{PIPELINE_PATH.stat().st_size:,} bytes"
    )


# ======================================================================
# SAVE RANDOM FOREST SEPARATELY
# ======================================================================

def save_random_forest(pipeline):
    """
    Save Random Forest separately for inspection/analysis.

    The complete pipeline remains the primary production artifact.
    """

    classifier = (
        pipeline.named_steps["classifier"]
    )

    joblib.dump(
        classifier,
        MODEL_PATH,
        compress=3
    )

    print()
    print(
        f"Random Forest model saved:"
    )

    print(
        MODEL_PATH
    )


# ======================================================================
# SAVE FEATURE METADATA
# ======================================================================

def save_feature_metadata(pipeline):
    """
    Save feature metadata required by the real-time system.
    """

    preprocessing = (
        pipeline.named_steps[
            "preprocessing"
        ]
    )

    variance_filter = (
        preprocessing.named_steps[
            "variance_filter"
        ]
    )

    support = (
        variance_filter
        .get_support()
    )

    retained_features = [
        feature
        for feature, keep
        in zip(
            EXPECTED_FEATURES,
            support
        )
        if keep
    ]

    removed_features = [
        feature
        for feature, keep
        in zip(
            EXPECTED_FEATURES,
            support
        )
        if not keep
    ]

    metadata = {

        "project_title": PROJECT_TITLE,

        "input_feature_count": len(
            EXPECTED_FEATURES
        ),

        "input_features": EXPECTED_FEATURES,

        "retained_feature_count": len(
            retained_features
        ),

        "retained_features": retained_features,

        "removed_feature_count": len(
            removed_features
        ),

        "removed_features": removed_features,

        "classes": [
            0,
            1
        ],

        "class_names": {
            "0": "NORMAL/BENIGN",
            "1": "ATTACK"
        },

        "model": {
            "type": "RandomForestClassifier",
            "n_estimators": 200,
            "criterion": "gini",
            "class_weight": "balanced",
            "random_state": 42
        },

        "preprocessing": [
            "median_imputation",
            "zero_variance_filter",
            "standard_scaling"
        ]
    }

    with open(
        FEATURES_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print()
    print(
        f"Feature metadata saved:"
    )

    print(
        FEATURES_PATH
    )

    print()
    print(
        f"Input features retained: "
        f"{len(retained_features)} / "
        f"{len(EXPECTED_FEATURES)}"
    )

    print()
    print("Features removed by variance filter:")

    for feature in removed_features:
        print(
            f"  - {feature}"
        )


# ======================================================================
# SAVE METRICS
# ======================================================================

def save_metrics(metrics):

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print()
    print(
        f"Metrics saved:"
    )

    print(
        METRICS_PATH
    )


# ======================================================================
# VERIFY PIPELINE
# ======================================================================

def verify_saved_pipeline():
    """
    Reload the saved pipeline and verify its structure.

    This is important because your previous pipeline was zero bytes.
    """

    print()
    print("#" * 70)
    print("VERIFYING SAVED PIPELINE")
    print("#" * 70)

    if not PIPELINE_PATH.exists():

        raise FileNotFoundError(
            f"Pipeline was not created: "
            f"{PIPELINE_PATH}"
        )

    file_size = (
        PIPELINE_PATH.stat().st_size
    )

    print()
    print(
        f"Pipeline size: "
        f"{file_size:,} bytes"
    )

    if file_size == 0:

        raise RuntimeError(
            "Pipeline file is zero bytes."
        )

    loaded = joblib.load(
        PIPELINE_PATH
    )

    print()
    print(
        f"Pipeline type: "
        f"{type(loaded)}"
    )

    print()
    print(
        "Pipeline steps:"
    )

    for name, step in loaded.steps:

        print(
            f"  - {name}: "
            f"{type(step).__name__}"
        )

    print()

    # --------------------------------------------------------------
    # Check input features.
    # --------------------------------------------------------------

    preprocessing = (
        loaded.named_steps[
            "preprocessing"
        ]
    )

    imputer = (
        preprocessing.named_steps[
            "imputer"
        ]
    )

    variance_filter = (
        preprocessing.named_steps[
            "variance_filter"
        ]
    )

    scaler = (
        preprocessing.named_steps[
            "scaler"
        ]
    )

    classifier = (
        loaded.named_steps[
            "classifier"
        ]
    )

    print(
        f"Input features : "
        f"{len(EXPECTED_FEATURES)}"
    )

    print(
        f"Imputer features: "
        f"{imputer.n_features_in_}"
    )

    print(
        f"Variance filter input: "
        f"{variance_filter.n_features_in_}"
    )

    print(
        f"Features retained: "
        f"{variance_filter.get_support().sum()}"
    )

    print(
        f"Classifier input: "
        f"{classifier.n_features_in_}"
    )

    print(
        f"Random Forest classes: "
        f"{classifier.classes_}"
    )

    print(
        f"Random Forest trees: "
        f"{classifier.n_estimators}"
    )

    print()
    print(
        "PIPELINE VERIFICATION SUCCESSFUL."
    )

    return loaded


# ======================================================================
# MAIN
# ======================================================================

def main():

    print()
    print("=" * 70)
    print(
        "WEB APPLICATION TRAFFIC ANOMALY DETECTION"
    )
    print("=" * 70)

    print()
    print(
        "Master's Project:"
    )

    print(
        PROJECT_TITLE
    )

    # --------------------------------------------------------------
    # Discover datasets
    # --------------------------------------------------------------

    datasets = (
        discover_training_datasets()
    )

    if not datasets:

        raise FileNotFoundError(
            "No CIC-IDS training datasets were found."
        )

    print_dataset_list(
        datasets
    )

    # --------------------------------------------------------------
    # Load all CIC datasets
    # --------------------------------------------------------------

    X, y = (
        load_all_training_data(
            datasets
        )
    )

    # --------------------------------------------------------------
    # Final cleaning
    # --------------------------------------------------------------

    X = clean_feature_matrix(
        X
    )

    # --------------------------------------------------------------
    # Free unnecessary memory
    # --------------------------------------------------------------

    gc.collect()

    # --------------------------------------------------------------
    # Train/test split
    # --------------------------------------------------------------

    print()
    print("#" * 70)
    print("TRAIN / TEST SPLIT")
    print("#" * 70)

    print()

    print(
        f"Total rows    : {len(X):,}"
    )

    print(
        f"Total features: {X.shape[1]}"
    )

    # --------------------------------------------------------------
    # IMPORTANT MEMORY OPTIMIZATION
    #
    # Instead of training on all 6.4 million records, use a
    # stratified maximum training population.
    #
    # This is still a very large dataset for a Master's project
    # and avoids exhausting RAM.
    #
    # We use up to 1,000,000 records for model development.
    # --------------------------------------------------------------

    MAX_MODEL_ROWS = 1_000_000

    if len(X) > MAX_MODEL_ROWS:

        print()
        print(
            f"Dataset contains {len(X):,} rows."
        )

        print(
            f"Sampling {MAX_MODEL_ROWS:,} rows "
            f"stratified by class for model training."
        )

        X_model, _, y_model, _ = (
            train_test_split(
                X,
                y,
                train_size=MAX_MODEL_ROWS,
                stratify=y,
                random_state=42
            )
        )

    else:

        X_model = X
        y_model = y

    # --------------------------------------------------------------
    # Release original dataset before training
    # --------------------------------------------------------------

    del X
    del y

    gc.collect()

    print()
    print(
        f"Rows used for modelling: "
        f"{len(X_model):,}"
    )

    # --------------------------------------------------------------
    # Train/test split
    # --------------------------------------------------------------

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X_model,
            y_model,
            test_size=0.20,
            stratify=y_model,
            random_state=42
        )
    )

    # --------------------------------------------------------------
    # Release model copy
    # --------------------------------------------------------------

    del X_model
    del y_model

    gc.collect()

    print()
    print(
        f"Training rows: "
        f"{len(X_train):,}"
    )

    print(
        f"Testing rows: "
        f"{len(X_test):,}"
    )

    print(
        f"Input features: "
        f"{X_train.shape[1]}"
    )

    # --------------------------------------------------------------
    # Train complete pipeline
    # --------------------------------------------------------------

    pipeline = train_model(
        X_train,
        y_train
    )

    # --------------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------------

    metrics = evaluate_model(
        pipeline,
        X_test,
        y_test
    )

    # --------------------------------------------------------------
    # Save pipeline
    # --------------------------------------------------------------

    save_complete_pipeline(
        pipeline
    )

    # --------------------------------------------------------------
    # Save Random Forest
    # --------------------------------------------------------------

    save_random_forest(
        pipeline
    )

    # --------------------------------------------------------------
    # Save feature metadata
    # --------------------------------------------------------------

    save_feature_metadata(
        pipeline
    )

    # --------------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------------

    save_metrics(
        metrics
    )

    # --------------------------------------------------------------
    # Release test/train data
    # --------------------------------------------------------------

    del X_train
    del X_test
    del y_train
    del y_test

    gc.collect()

    # --------------------------------------------------------------
    # Verify saved artifact
    # --------------------------------------------------------------

    verify_saved_pipeline()

    # --------------------------------------------------------------
    # Final output
    # --------------------------------------------------------------

    print()
    print("=" * 70)
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print()
    print("Generated model files:")

    print(
        f"  1. {PIPELINE_PATH}"
    )

    print(
        f"  2. {MODEL_PATH}"
    )

    print(
        f"  3. {FEATURES_PATH}"
    )

    print(
        f"  4. {METRICS_PATH}"
    )

    print()
    print(
        "The COMPLETE pipeline is now ready for "
        "real-time detection."
    )

    print()
    print(
        "Real-time architecture:"
    )

    print(
        "Wireshark/tshark"
    )

    print(
        "       ↓"
    )

    print(
        "CICFlowMeter"
    )

    print(
        "       ↓"
    )

    print(
        "78 CICFlowMeter features"
    )

    print(
        "       ↓"
    )

    print(
        "web_attack_detection_pipeline.joblib"
    )

    print(
        "       ↓"
    )

    print(
        "NORMAL / ATTACK"
    )

    print()


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    main()