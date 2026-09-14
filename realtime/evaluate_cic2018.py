"""
======================================================================
CIC-IDS-2018 EXTERNAL MODEL EVALUATION
======================================================================

Master's Project:
ANOMALY DETECTION IN WEB APPLICATION TRAFFIC FOR REAL-TIME
CYBERATTACK DETECTION

Purpose
-------
Evaluate the trained CIC-IDS-2017 Random Forest pipeline against
CIC-IDS-2018 as an independent external dataset.

The script:

1. Loads the trained model.
2. Loads CIC-IDS-2018.
3. Maps CIC-2018 feature names to the model feature names.
4. Generates attack probabilities.
5. Performs threshold analysis.
6. Automatically selects the threshold with the best F1 score.
7. Reports the precision/recall trade-off.
8. Performs final evaluation using the optimized threshold.
9. Saves all evaluation results to JSON.

IMPORTANT
---------
CIC-IDS-2018 uses abbreviated CICFlowMeter feature names.

Example:

    CIC-2018:
        Tot Fwd Pkts

    Model:
        Total Fwd Packets

Therefore the dataset columns are explicitly mapped to the
canonical model feature names before prediction.

No missing model features should be artificially created when
the mapping is correct.
======================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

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

DATASET_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "CIC-IDS-2018"
    / "cic.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "models"
    / "cic2018_evaluation_metrics.json"
)
THRESHOLD_PATH = (
    PROJECT_ROOT
    / "models"
    / "detection_threshold.json"
)


# ======================================================================
# THRESHOLD CONFIGURATION
# ======================================================================

# Test thresholds from 0.01 to 0.50.
#
# This is especially important for this project because the model's
# probability distribution shows that many attacks have probabilities
# below the conventional 0.50 decision boundary.

THRESHOLDS = np.arange(
    0.01,
    0.51,
    0.01
)

DEFAULT_THRESHOLD = 0.50


# ======================================================================
# CIC-2018 -> MODEL FEATURE MAPPING
# ======================================================================

CIC2018_TO_MODEL = {

    "Dst Port":
        "Destination Port",

    "Flow Duration":
        "Flow Duration",

    "Tot Fwd Pkts":
        "Total Fwd Packets",

    "Tot Bwd Pkts":
        "Total Backward Packets",

    "TotLen Fwd Pkts":
        "Total Length of Fwd Packets",

    "TotLen Bwd Pkts":
        "Total Length of Bwd Packets",

    "Fwd Pkt Len Max":
        "Fwd Packet Length Max",

    "Fwd Pkt Len Min":
        "Fwd Packet Length Min",

    "Fwd Pkt Len Mean":
        "Fwd Packet Length Mean",

    "Fwd Pkt Len Std":
        "Fwd Packet Length Std",

    "Bwd Pkt Len Max":
        "Bwd Packet Length Max",

    "Bwd Pkt Len Min":
        "Bwd Packet Length Min",

    "Bwd Pkt Len Mean":
        "Bwd Packet Length Mean",

    "Bwd Pkt Len Std":
        "Bwd Packet Length Std",

    "Flow Byts/s":
        "Flow Bytes/s",

    "Flow Pkts/s":
        "Flow Packets/s",

    "Flow IAT Mean":
        "Flow IAT Mean",

    "Flow IAT Std":
        "Flow IAT Std",

    "Flow IAT Max":
        "Flow IAT Max",

    "Flow IAT Min":
        "Flow IAT Min",

    "Fwd IAT Tot":
        "Fwd IAT Total",

    "Fwd IAT Mean":
        "Fwd IAT Mean",

    "Fwd IAT Std":
        "Fwd IAT Std",

    "Fwd IAT Max":
        "Fwd IAT Max",

    "Fwd IAT Min":
        "Fwd IAT Min",

    "Bwd IAT Tot":
        "Bwd IAT Total",

    "Bwd IAT Mean":
        "Bwd IAT Mean",

    "Bwd IAT Std":
        "Bwd IAT Std",

    "Bwd IAT Max":
        "Bwd IAT Max",

    "Bwd IAT Min":
        "Bwd IAT Min",

    "Fwd PSH Flags":
        "Fwd PSH Flags",

    "Bwd PSH Flags":
        "Bwd PSH Flags",

    "Fwd URG Flags":
        "Fwd URG Flags",

    "Bwd URG Flags":
        "Bwd URG Flags",

    "Fwd Header Len":
        "Fwd Header Length",

    "Bwd Header Len":
        "Bwd Header Length",

    "Fwd Pkts/s":
        "Fwd Packets/s",

    "Bwd Pkts/s":
        "Bwd Packets/s",

    "Pkt Len Min":
        "Min Packet Length",

    "Pkt Len Max":
        "Max Packet Length",

    "Pkt Len Mean":
        "Packet Length Mean",

    "Pkt Len Std":
        "Packet Length Std",

    "Pkt Len Var":
        "Packet Length Variance",

    "FIN Flag Cnt":
        "FIN Flag Count",

    "SYN Flag Cnt":
        "SYN Flag Count",

    "RST Flag Cnt":
        "RST Flag Count",

    "PSH Flag Cnt":
        "PSH Flag Count",

    "ACK Flag Cnt":
        "ACK Flag Count",

    "URG Flag Cnt":
        "URG Flag Count",

    "CWE Flag Count":
        "CWE Flag Count",

    "ECE Flag Cnt":
        "ECE Flag Count",

    "Down/Up Ratio":
        "Down/Up Ratio",

    "Pkt Size Avg":
        "Average Packet Size",

    "Fwd Seg Size Avg":
        "Avg Fwd Segment Size",

    "Bwd Seg Size Avg":
        "Avg Bwd Segment Size",

    "Fwd Byts/b Avg":
        "Fwd Avg Bytes/Bulk",

    "Fwd Pkts/b Avg":
        "Fwd Avg Packets/Bulk",

    "Fwd Blk Rate Avg":
        "Fwd Avg Bulk Rate",

    "Bwd Byts/b Avg":
        "Bwd Avg Bytes/Bulk",

    "Bwd Pkts/b Avg":
        "Bwd Avg Packets/Bulk",

    "Bwd Blk Rate Avg":
        "Bwd Avg Bulk Rate",

    "Subflow Fwd Pkts":
        "Subflow Fwd Packets",

    "Subflow Fwd Byts":
        "Subflow Fwd Bytes",

    "Subflow Bwd Pkts":
        "Subflow Bwd Packets",

    "Subflow Bwd Byts":
        "Subflow Bwd Bytes",

    "Init Fwd Win Byts":
        "Init_Win_bytes_forward",

    "Init Bwd Win Byts":
        "Init_Win_bytes_backward",

    "Fwd Act Data Pkts":
        "act_data_pkt_fwd",

    "Fwd Seg Size Min":
        "min_seg_size_forward",

    "Active Mean":
        "Active Mean",

    "Active Std":
        "Active Std",

    "Active Max":
        "Active Max",

    "Active Min":
        "Active Min",

    "Idle Mean":
        "Idle Mean",

    "Idle Std":
        "Idle Std",

    "Idle Max":
        "Idle Max",

    "Idle Min":
        "Idle Min",
}


# ======================================================================
# LABEL CONVERSION
# ======================================================================

def convert_labels(series):

    return (
        series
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


# ======================================================================
# LOAD MODEL
# ======================================================================

def load_model():

    print("Loading trained model...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    print()
    print(f"Model: {type(model).__name__}")
    print(
        f"Input features: "
        f"{model.n_features_in_}"
    )
    print(
        f"Classes: "
        f"{model.classes_}"
    )

    return model


# ======================================================================
# LOAD MODEL FEATURES
# ======================================================================

def load_model_features():

    print()
    print("Loading model feature metadata...")

    with open(
        FEATURES_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    features = metadata["input_features"]

    print(
        f"Model feature count: {len(features)}"
    )

    return features


# ======================================================================
# LOAD CIC-IDS-2018
# ======================================================================

def load_dataset():

    print()
    print("Loading CIC-IDS-2018 dataset...")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    print()
    print("Dataset loaded:")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    return df


# ======================================================================
# PREPARE FEATURES
# ======================================================================

def prepare_features(df, model_features):

    print()
    print("Preparing CIC-IDS-2018 features...")

    df = df.copy()

    # --------------------------------------------------------------
    # Clean column names
    # --------------------------------------------------------------

    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
    )

    # --------------------------------------------------------------
    # Check Label
    # --------------------------------------------------------------

    if "Label" not in df.columns:

        raise ValueError(
            "CIC-IDS-2018 dataset does not contain Label column."
        )

    # --------------------------------------------------------------
    # Create target
    # --------------------------------------------------------------

    y = convert_labels(df["Label"])

    # --------------------------------------------------------------
    # Rename CIC-2018 features to canonical model names
    # --------------------------------------------------------------

    df.rename(
        columns=CIC2018_TO_MODEL,
        inplace=True
    )

    # --------------------------------------------------------------
    # Remove identifiers / non-ML columns
    # --------------------------------------------------------------

    drop_columns = [
        "Flow ID",
        "Src IP",
        "Dst IP",
        "Src Port",
        "Protocol",
        "Timestamp",
        "Label",
    ]

    df.drop(
        columns=[
            column
            for column in drop_columns
            if column in df.columns
        ],
        inplace=True,
        errors="ignore"
    )

    # --------------------------------------------------------------
    # Check model features
    # --------------------------------------------------------------

    missing = [
        feature
        for feature in model_features
        if feature not in df.columns
    ]

    print()

    if missing:

        print("WARNING:")
        print(
            f"{len(missing)} model features are missing."
        )

        for feature in missing:
            print(f"  - {feature}")

        raise ValueError(
            "Feature mapping is incomplete. "
            "Do NOT evaluate the model until all "
            "model features are available."
        )

    print("SUCCESS:")

    print(
        f"All {len(model_features)} model features are available."
    )

    # --------------------------------------------------------------
    # Select exact feature order
    # --------------------------------------------------------------

    X = df[
        model_features
    ].copy()

    # --------------------------------------------------------------
    # Numeric conversion
    # --------------------------------------------------------------

    for column in X.columns:

        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    # --------------------------------------------------------------
    # Replace infinity
    # --------------------------------------------------------------

    X.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    print()
    print(
        f"Evaluation features: {X.shape[1]}"
    )

    print(
        f"Evaluation rows: {len(X):,}"
    )

    print()
    print("CIC-IDS-2018 class distribution:")

    print(
        y.map({
            0: "NORMAL",
            1: "ATTACK"
        }).value_counts()
    )

    return X, y


# ======================================================================
# ATTACK PROBABILITY ANALYSIS
# ======================================================================

def analyze_attack_probabilities(
    attack_probability,
    y
):

    print()
    print("=" * 70)
    print("ATTACK PROBABILITY ANALYSIS")
    print("=" * 70)

    normal_probability = (
        attack_probability[y == 0]
    )

    attack_probability_actual = (
        attack_probability[y == 1]
    )

    print()
    print(
        "NORMAL traffic attack-probability statistics:"
    )

    print(
        f"Minimum : "
        f"{normal_probability.min():.6f}"
    )

    print(
        f"Mean    : "
        f"{normal_probability.mean():.6f}"
    )

    print(
        f"Median  : "
        f"{np.median(normal_probability):.6f}"
    )

    print(
        f"Maximum : "
        f"{normal_probability.max():.6f}"
    )

    print()
    print(
        "ATTACK traffic attack-probability statistics:"
    )

    print(
        f"Minimum : "
        f"{attack_probability_actual.min():.6f}"
    )

    print(
        f"Mean    : "
        f"{attack_probability_actual.mean():.6f}"
    )

    print(
        f"Median  : "
        f"{np.median(attack_probability_actual):.6f}"
    )

    print(
        f"Maximum : "
        f"{attack_probability_actual.max():.6f}"
    )


# ======================================================================
# THRESHOLD ANALYSIS
# ======================================================================

def analyze_thresholds(
    attack_probability,
    y
):

    print()
    print("=" * 70)
    print("THRESHOLD ANALYSIS")
    print("=" * 70)

    print()
    print(
        f"{'Threshold':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1':<12}"
        f"{'Accuracy':<12}"
    )

    print("-" * 60)

    threshold_results = []

    for threshold in THRESHOLDS:

        threshold_predictions = (
            attack_probability >= threshold
        ).astype(int)

        threshold_precision = precision_score(
            y,
            threshold_predictions,
            zero_division=0
        )

        threshold_recall = recall_score(
            y,
            threshold_predictions,
            zero_division=0
        )

        threshold_f1 = f1_score(
            y,
            threshold_predictions,
            zero_division=0
        )

        threshold_accuracy = accuracy_score(
            y,
            threshold_predictions
        )

        result = {
            "threshold": round(
                float(threshold),
                2
            ),

            "precision": float(
                threshold_precision
            ),

            "recall": float(
                threshold_recall
            ),

            "f1": float(
                threshold_f1
            ),

            "accuracy": float(
                threshold_accuracy
            )
        }

        threshold_results.append(result)

        print(
            f"{threshold:<12.2f}"
            f"{threshold_precision:<12.4f}"
            f"{threshold_recall:<12.4f}"
            f"{threshold_f1:<12.4f}"
            f"{threshold_accuracy:<12.4f}"
        )

    return threshold_results


# ======================================================================
# SELECT BEST THRESHOLD
# ======================================================================

def select_best_threshold(
    threshold_results
):

    if not threshold_results:

        raise ValueError(
            "No threshold evaluation results available."
        )

    # --------------------------------------------------------------
    # Select highest F1.
    #
    # In case of an F1 tie, choose the HIGHER threshold.
    #
    # This favors precision and reduces false positives.
    # --------------------------------------------------------------

    best_result = max(
        threshold_results,
        key=lambda result: (
            result["f1"],
            result["threshold"]
        )
    )

    best_threshold = (
        best_result["threshold"]
    )
        # --------------------------------------------------------------
    # Save optimized detection threshold
    # --------------------------------------------------------------

    threshold_metadata = {
        "threshold": float(best_threshold),
        "selection_metric": "F1",
        "dataset_used_for_selection": "CIC-IDS-2018",
        "precision": float(best_result["precision"]),
        "recall": float(best_result["recall"]),
        "f1_score": float(best_result["f1"]),
        "accuracy": float(best_result["accuracy"])
    }

    with open(
        THRESHOLD_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            threshold_metadata,
            file,
            indent=4
        )

    print()
    print(
        f"Optimized detection threshold saved to:"
    )
    print(THRESHOLD_PATH)
    
    print()
    print("=" * 70)
    print("BEST THRESHOLD SELECTION")
    print("=" * 70)

    print()
    print(
        f"Selection criterion : Highest F1 Score"
    )

    print(
        f"Best threshold     : "
        f"{best_threshold:.2f}"
    )

    print(
        f"Precision          : "
        f"{best_result['precision']:.4f}"
    )

    print(
        f"Recall             : "
        f"{best_result['recall']:.4f}"
    )

    print(
        f"F1 Score           : "
        f"{best_result['f1']:.4f}"
    )

    print(
        f"Accuracy           : "
        f"{best_result['accuracy']:.4f}"
    )

    return best_threshold, best_result


# ======================================================================
# PRECISION / RECALL TRADE-OFF REPORT
# ======================================================================

def report_tradeoff(
    threshold_results,
    best_threshold
):

    print()
    print("=" * 70)
    print("PRECISION / RECALL TRADE-OFF")
    print("=" * 70)

    # --------------------------------------------------------------
    # Important operating points
    # --------------------------------------------------------------

    operating_points = [
        0.50,
        0.30,
        0.20,
        0.15,
        0.10,
        0.05,
        best_threshold
    ]

    # Remove duplicates while preserving order
    operating_points = list(
        dict.fromkeys(
            round(float(x), 2)
            for x in operating_points
        )
    )

    print()

    print(
        f"{'Threshold':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1':<12}"
        f"{'Interpretation'}"
    )

    print("-" * 85)

    for threshold in operating_points:

        matching = [
            result
            for result in threshold_results
            if result["threshold"] == threshold
        ]

        if not matching:
            continue

        result = matching[0]

        if threshold == best_threshold:

            interpretation = (
                "SELECTED - best F1"
            )

        elif threshold >= 0.30:

            interpretation = (
                "Higher precision / lower recall"
            )

        elif threshold <= 0.10:

            interpretation = (
                "Higher recall / more alerts"
            )

        else:

            interpretation = (
                "Balanced operating region"
            )

        print(
            f"{threshold:<12.2f}"
            f"{result['precision']:<12.4f}"
            f"{result['recall']:<12.4f}"
            f"{result['f1']:<12.4f}"
            f"{interpretation}"
        )


# ======================================================================
# FINAL EVALUATION
# ======================================================================

def calculate_metrics(
    y,
    predictions,
    attack_probability
):

    accuracy = accuracy_score(
        y,
        predictions
    )

    precision = precision_score(
        y,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y,
        attack_probability
    )

    cm = confusion_matrix(
        y,
        predictions
    )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "confusion_matrix": cm
    }


# ======================================================================
# PRINT FINAL EVALUATION
# ======================================================================

def print_final_evaluation(
    y,
    predictions,
    metrics,
    threshold
):

    print()
    print("=" * 70)
    print(
        "CIC-IDS-2018 EXTERNAL PERFORMANCE"
    )
    print("=" * 70)

    print()
    print(
        f"Selected threshold: {threshold:.2f}"
    )

    print()
    print(
        f"Accuracy : "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"Precision: "
        f"{metrics['precision']:.4f}"
    )

    print(
        f"Recall   : "
        f"{metrics['recall']:.4f}"
    )

    print(
        f"F1 Score : "
        f"{metrics['f1_score']:.4f}"
    )

    print(
        f"ROC-AUC  : "
        f"{metrics['roc_auc']:.4f}"
    )

    # --------------------------------------------------------------
    # Classification report
    # --------------------------------------------------------------

    print()
    print("=" * 70)
    print("CLASSIFICATION REPORT")
    print("=" * 70)

    print(
        classification_report(
            y,
            predictions,
            target_names=[
                "NORMAL",
                "ATTACK"
            ],
            digits=4,
            zero_division=0
        )
    )

    # --------------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------------

    cm = metrics["confusion_matrix"]

    print("=" * 70)
    print("CONFUSION MATRIX")
    print("=" * 70)

    print()
    print(
        "                 Predicted"
    )

    print(
        "              Normal  Attack"
    )

    print(
        f"Actual Normal "
        f"{cm[0, 0]:8d} "
        f"{cm[0, 1]:7d}"
    )

    print(
        f"Actual Attack "
        f"{cm[1, 0]:9d} "
        f"{cm[1, 1]:7d}"
    )


# ======================================================================
# MAIN EVALUATION
# ======================================================================

def evaluate():

    print()
    print("=" * 70)
    print(
        "CIC-IDS-2018 EXTERNAL MODEL EVALUATION"
    )
    print("=" * 70)

    # --------------------------------------------------------------
    # Load model
    # --------------------------------------------------------------

    model = load_model()

    # --------------------------------------------------------------
    # Load model features
    # --------------------------------------------------------------

    model_features = load_model_features()

    # --------------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------------

    df = load_dataset()

    # --------------------------------------------------------------
    # Prepare features
    # --------------------------------------------------------------

    X, y = prepare_features(
        df,
        model_features
    )

    # --------------------------------------------------------------
    # Generate probabilities
    # --------------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "GENERATING CIC-IDS-2018 PREDICTIONS"
    )
    print("=" * 70)

    print()
    print(
        "Generating attack probabilities..."
    )

    probabilities = model.predict_proba(X)

    # --------------------------------------------------------------
    # Identify ATTACK probability
    # --------------------------------------------------------------

    class_labels = list(
        model.named_steps[
            "classifier"
        ].classes_
    )

    if 1 not in class_labels:

        raise ValueError(
            "Model does not contain class 1 (ATTACK)."
        )

    attack_index = class_labels.index(1)

    attack_probability = (
        probabilities[:, attack_index]
    )

    print()
    print(
        "Attack probabilities generated."
    )

    # --------------------------------------------------------------
    # Analyze probability distribution
    # --------------------------------------------------------------

    analyze_attack_probabilities(
        attack_probability,
        y
    )

    # --------------------------------------------------------------
    # Threshold analysis
    # --------------------------------------------------------------

    threshold_results = analyze_thresholds(
        attack_probability,
        y
    )

    # --------------------------------------------------------------
    # Select best threshold
    # --------------------------------------------------------------

    best_threshold, best_threshold_result = (
        select_best_threshold(
            threshold_results
        )
    )

    # --------------------------------------------------------------
    # Report precision / recall trade-off
    # --------------------------------------------------------------

    report_tradeoff(
        threshold_results,
        best_threshold
    )

    # ==================================================================
    # DEFAULT 0.50 PERFORMANCE
    # ==================================================================

    default_predictions = (
        attack_probability >= DEFAULT_THRESHOLD
    ).astype(int)

    default_metrics = calculate_metrics(
        y,
        default_predictions,
        attack_probability
    )

    # ==================================================================
    # OPTIMIZED PERFORMANCE
    # ==================================================================

    optimized_predictions = (
        attack_probability >= best_threshold
    ).astype(int)

    optimized_metrics = calculate_metrics(
        y,
        optimized_predictions,
        attack_probability
    )

    # --------------------------------------------------------------
    # Print optimized final evaluation
    # --------------------------------------------------------------

    print_final_evaluation(
        y,
        optimized_predictions,
        optimized_metrics,
        best_threshold
    )

    # ==================================================================
    # COMPARE DEFAULT VS OPTIMIZED
    # ==================================================================

    print()
    print("=" * 70)
    print("DEFAULT VS OPTIMIZED THRESHOLD")
    print("=" * 70)

    print()

    print(
        f"{'Metric':<15}"
        f"{'0.50 Default':<18}"
        f"{'Optimized':<18}"
    )

    print("-" * 51)

    print(
        f"{'Threshold':<15}"
        f"{DEFAULT_THRESHOLD:<18.2f}"
        f"{best_threshold:<18.2f}"
    )

    print(
        f"{'Precision':<15}"
        f"{default_metrics['precision']:<18.4f}"
        f"{optimized_metrics['precision']:<18.4f}"
    )

    print(
        f"{'Recall':<15}"
        f"{default_metrics['recall']:<18.4f}"
        f"{optimized_metrics['recall']:<18.4f}"
    )

    print(
        f"{'F1 Score':<15}"
        f"{default_metrics['f1_score']:<18.4f}"
        f"{optimized_metrics['f1_score']:<18.4f}"
    )

    print(
        f"{'Accuracy':<15}"
        f"{default_metrics['accuracy']:<18.4f}"
        f"{optimized_metrics['accuracy']:<18.4f}"
    )

    print(
        f"{'ROC-AUC':<15}"
        f"{default_metrics['roc_auc']:<18.4f}"
        f"{optimized_metrics['roc_auc']:<18.4f}"
    )

    # ==================================================================
    # SAVE RESULTS
    # ==================================================================

    metrics = {

        "dataset":
            "CIC-IDS-2018",

        "evaluation_type":
            "External evaluation",

        "model":
            "RandomForestClassifier",

        "input_features":
            len(model_features),

        "rows_evaluated":
            len(X),

        # ----------------------------------------------------------
        # Threshold configuration
        # ----------------------------------------------------------

        "threshold_selection": {

            "method":
                "Maximum F1 score",

            "default_threshold":
                DEFAULT_THRESHOLD,

            "optimized_threshold":
                float(best_threshold),

            "best_threshold_metrics": {

                "precision":
                    float(
                        best_threshold_result[
                            "precision"
                        ]
                    ),

                "recall":
                    float(
                        best_threshold_result[
                            "recall"
                        ]
                    ),

                "f1_score":
                    float(
                        best_threshold_result[
                            "f1"
                        ]
                    ),

                "accuracy":
                    float(
                        best_threshold_result[
                            "accuracy"
                        ]
                    )
            }
        },

        # ----------------------------------------------------------
        # Optimized metrics
        # ----------------------------------------------------------

        "optimized_metrics": {

            "threshold":
                float(best_threshold),

            "accuracy":
                optimized_metrics["accuracy"],

            "precision":
                optimized_metrics["precision"],

            "recall":
                optimized_metrics["recall"],

            "f1_score":
                optimized_metrics["f1_score"],

            "roc_auc":
                optimized_metrics["roc_auc"],

            "confusion_matrix":
                optimized_metrics[
                    "confusion_matrix"
                ].tolist()
        },

        # ----------------------------------------------------------
        # Original 0.50 metrics
        # ----------------------------------------------------------

        "default_0.50_metrics": {

            "threshold":
                DEFAULT_THRESHOLD,

            "accuracy":
                default_metrics["accuracy"],

            "precision":
                default_metrics["precision"],

            "recall":
                default_metrics["recall"],

            "f1_score":
                default_metrics["f1_score"],

            "roc_auc":
                default_metrics["roc_auc"],

            "confusion_matrix":
                default_metrics[
                    "confusion_matrix"
                ].tolist()
        },

        # ----------------------------------------------------------
        # Complete threshold analysis
        # ----------------------------------------------------------

        "threshold_analysis":
            threshold_results,

        # ----------------------------------------------------------
        # Class distribution
        # ----------------------------------------------------------

        "class_distribution": {

            "NORMAL":
                int((y == 0).sum()),

            "ATTACK":
                int((y == 1).sum())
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

    # --------------------------------------------------------------
    # Final message
    # --------------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "EVALUATION SUMMARY"
    )
    print("=" * 70)

    print()

    print(
        f"Default threshold : "
        f"{DEFAULT_THRESHOLD:.2f}"
    )

    print(
        f"Best F1 threshold : "
        f"{best_threshold:.2f}"
    )

    print(
        f"Best F1 score     : "
        f"{optimized_metrics['f1_score']:.4f}"
    )

    print(
        f"Precision         : "
        f"{optimized_metrics['precision']:.4f}"
    )

    print(
        f"Recall            : "
        f"{optimized_metrics['recall']:.4f}"
    )

    print(
        f"Accuracy          : "
        f"{optimized_metrics['accuracy']:.4f}"
    )

    print(
        f"ROC-AUC           : "
        f"{optimized_metrics['roc_auc']:.4f}"
    )

    print()
    print(
        "External evaluation metrics saved to:"
    )

    print(OUTPUT_PATH)

    print()
    print("=" * 70)
    print(
        "CIC-IDS-2018 EXTERNAL EVALUATION COMPLETE"
    )
    print("=" * 70)


# ======================================================================
# MAIN
# ======================================================================

if __name__ == "__main__":

    try:

        evaluate()

    except Exception as error:

        print()
        print("=" * 70)
        print("EVALUATION ERROR")
        print("=" * 70)

        print(error)

        raise