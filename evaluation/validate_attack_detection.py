import os
import sys
import joblib
import pandas as pd
import numpy as np

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "web_attack_detection_pipeline.joblib"
)

DATASET_DIR = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "CIC-IDS-2017"
)


# ============================================================
# DATASET FILES
# ============================================================

DATASET_FILES = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
]


# ============================================================
# LABEL NORMALIZATION
# ============================================================

def normalize_label(value):
    """
    Convert CIC-IDS labels into binary labels.

    0 = BENIGN
    1 = ATTACK
    """

    if pd.isna(value):
        return 0

    label = str(value).strip().upper()

    if label in {
        "BENIGN",
        "NORMAL",
        "0"
    }:
        return 0

    return 1


# ============================================================
# CLEAN COLUMN NAMES
# ============================================================

def clean_columns(df):

    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
    )

    return df


# ============================================================
# LOAD DATA
# ============================================================

def load_dataset():

    frames = []

    print("=" * 78)
    print("LOADING CIC-IDS-2017 DATA")
    print("=" * 78)

    for filename in DATASET_FILES:

        path = os.path.join(DATASET_DIR, filename)

        if not os.path.exists(path):
            print(f"WARNING: File not found: {filename}")
            continue

        print(f"\nLoading: {filename}")

        df = pd.read_csv(
            path,
            low_memory=False
        )

        df = clean_columns(df)

        print(f"Rows    : {len(df):,}")
        print(f"Columns : {len(df.columns)}")

        frames.append(df)

    if not frames:
        raise FileNotFoundError(
            "No CIC-IDS-2017 CSV files were found."
        )

    data = pd.concat(
        frames,
        ignore_index=True
    )

    return data


# ============================================================
# FIND LABEL COLUMN
# ============================================================

def find_label_column(df):

    candidates = [
        "Label",
        "label",
        " Label"
    ]

    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        "Could not find the Label column."
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 78)
    print("CIC-IDS-2017 ATTACK DETECTION VALIDATION")
    print("=" * 78)

    print(f"\nModel:")
    print(MODEL_PATH)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    print("\nLoading trained ML pipeline...")

    pipeline = joblib.load(MODEL_PATH)

    print("Model loaded successfully.")

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    data = load_dataset()

    print("\n")
    print("=" * 78)
    print("COMBINED DATASET")
    print("=" * 78)

    print(f"Total rows    : {len(data):,}")
    print(f"Total columns : {len(data.columns)}")

    # --------------------------------------------------------
    # LABEL
    # --------------------------------------------------------

    label_column = find_label_column(data)

    print(f"\nLabel column: {label_column}")

    print("\nOriginal label distribution:")

    print(
        data[label_column]
        .value_counts(dropna=False)
        .to_string()
    )

    y = data[label_column].apply(
        normalize_label
    )

    # --------------------------------------------------------
    # REMOVE LABEL
    # --------------------------------------------------------

    X = data.drop(
        columns=[label_column]
    )

    # Remove possible unnamed columns
    unnamed = [
        c for c in X.columns
        if str(c).lower().startswith("unnamed")
    ]

    if unnamed:
        X = X.drop(columns=unnamed)

    # --------------------------------------------------------
    # NUMERIC CONVERSION
    # --------------------------------------------------------

    for column in X.columns:

        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    # Replace infinite values

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Missing numeric values

    X = X.fillna(0)

    print("\nPrepared feature matrix:")
    print(f"Rows    : {len(X):,}")
    print(f"Columns : {len(X.columns)}")

    # --------------------------------------------------------
    # SAMPLE FOR INITIAL VALIDATION
    # --------------------------------------------------------

    # To avoid consuming excessive RAM during the first run,
    # validate a balanced sample.

    normal_indices = np.where(
        y.values == 0
    )[0]

    attack_indices = np.where(
        y.values == 1
    )[0]

    print("\nClass distribution:")
    print(f"Normal : {len(normal_indices):,}")
    print(f"Attack : {len(attack_indices):,}")

    if len(attack_indices) == 0:
        raise ValueError(
            "No attack records were found."
        )

    # Maximum number from each class for initial validation
    sample_per_class = min(
        100000,
        len(normal_indices),
        len(attack_indices)
    )

    rng = np.random.default_rng(42)

    selected_normal = rng.choice(
        normal_indices,
        size=sample_per_class,
        replace=False
    )

    selected_attack = rng.choice(
        attack_indices,
        size=sample_per_class,
        replace=False
    )

    selected_indices = np.concatenate([
        selected_normal,
        selected_attack
    ])

    rng.shuffle(selected_indices)

    X_test = X.iloc[selected_indices]
    y_test = y.iloc[selected_indices]

    print("\nValidation sample:")
    print(f"Normal : {sum(y_test == 0):,}")
    print(f"Attack : {sum(y_test == 1):,}")
    print(f"Total  : {len(y_test):,}")

    # --------------------------------------------------------
    # MODEL FEATURES
    # --------------------------------------------------------

    if hasattr(
        pipeline,
        "feature_names_in_"
    ):

        expected_features = list(
            pipeline.feature_names_in_
        )

        print(
            f"\nModel expects "
            f"{len(expected_features)} features."
        )

        missing = [
            f for f in expected_features
            if f not in X_test.columns
        ]

        if missing:

            print("\nMissing model features:")

            for feature in missing:
                print(f"  - {feature}")

            raise ValueError(
                "Dataset does not contain all "
                "required model features."
            )

        X_test = X_test[
            expected_features
        ]

    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    print("\n")
    print("=" * 78)
    print("RUNNING MODEL PREDICTION")
    print("=" * 78)

    predictions = pipeline.predict(
        X_test
    )

    # Probability

    probabilities = None

    if hasattr(
        pipeline,
        "predict_proba"
    ):

        probabilities = pipeline.predict_proba(
            X_test
        )[:, 1]

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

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

    print("\n")
    print("=" * 78)
    print("ATTACK DETECTION RESULTS")
    print("=" * 78)

    print(
        f"\nAccuracy  : {accuracy:.4f}"
    )

    print(
        f"Precision : {precision:.4f}"
    )

    print(
        f"Recall    : {recall:.4f}"
    )

    print(
        f"F1-score  : {f1:.4f}"
    )

    if probabilities is not None:

        try:

            auc = roc_auc_score(
                y_test,
                probabilities
            )

            print(
                f"ROC-AUC   : {auc:.4f}"
            )

        except Exception:
            pass

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        predictions
    )

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=[
                "NORMAL",
                "ATTACK"
            ],
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    results_dir = os.path.join(
        PROJECT_ROOT,
        "results"
    )

    os.makedirs(
        results_dir,
        exist_ok=True
    )

    output_file = os.path.join(
        results_dir,
        "cic_ids_2017_attack_validation.csv"
    )

    result_df = pd.DataFrame({

        "actual": y_test.values,

        "prediction": predictions,

    })

    if probabilities is not None:

        result_df[
            "attack_probability"
        ] = probabilities

    result_df.to_csv(
        output_file,
        index=False
    )

    print(
        f"\nValidation results saved to:"
    )

    print(output_file)

    print("\nValidation complete.")


if __name__ == "__main__":
    main()