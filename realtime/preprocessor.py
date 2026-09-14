import pandas as pd
import numpy as np
import joblib
from pathlib import Path


# Columns that identify a connection rather than describe
# its traffic behaviour.
IDENTIFIER_COLUMNS = [
    "Flow ID",
    "Src IP",
    "Dst IP",
    "Timestamp",
]


PROJECT_ROOT = Path(__file__).parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "web_attack_detection_pipeline.joblib"
)


def load_model():
    """
    Load the trained web attack detection pipeline.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    pipeline = joblib.load(MODEL_PATH)

    return pipeline


def load_flow_csv(csv_path):
    """
    Load a CICFlowMeter CSV file.
    """

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"File not found: {csv_path}"
        )

    df = pd.read_csv(csv_path)

    print(f"Loaded: {csv_path}")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    return df


def prepare_features(df, pipeline):
    """
    Prepare CICFlowMeter flow records for machine learning.

    This function normalizes differences between CICFlowMeter
    column naming conventions and the feature names used by
    the trained ML pipeline.
    """

    data = df.copy()

    # ---------------------------------------------------------
    # 1. Keep original label if available
    # ---------------------------------------------------------

    label = None

    if "Label" in data.columns:
        label = data["Label"].copy()

    # ---------------------------------------------------------
    # 2. Normalize CICFlowMeter column names
    # ---------------------------------------------------------
    #
    # Different CICFlowMeter versions/builds can produce
    # slightly different names for the same feature.
    #
    # The trained model must receive the exact names it
    # saw during training.
    # ---------------------------------------------------------

    COLUMN_ALIASES = {
                # Destination port
        "Dst Port":
            "Destination Port",

        # Packet length
        "Packet Length Min":
            "Min Packet Length",

        "Packet Length Max":
            "Max Packet Length",
        # Packet counts
        "Total Fwd Packet":
            "Total Fwd Packets",

        "Total Bwd packets":
            "Total Backward Packets",

        # Packet lengths
        "Total Length of Fwd Packet":
            "Total Length of Fwd Packets",

        "Total Length of Bwd Packet":
            "Total Length of Bwd Packets",

        # Packet length max
        "Fwd PacketLength Max":
            "Fwd Packet Length Max",

        # Flags
        "CWR Flag Count":
            "CWE Flag Count",

        # Segment sizes
        "Fwd Segment Size Avg":
            "Avg Fwd Segment Size",

        "Bwd Segment Size Avg":
            "Avg Bwd Segment Size",

        # Bulk statistics
        "Fwd Bytes/Bulk Avg":
            "Fwd Avg Bytes/Bulk",

        "Fwd Packet/Bulk Avg":
            "Fwd Avg Packets/Bulk",

        "Fwd Bulk Rate Avg":
            "Fwd Avg Bulk Rate",

        "Bwd Bytes/Bulk Avg":
            "Bwd Avg Bytes/Bulk",

        "Bwd Packet/Bulk Avg":
            "Bwd Avg Packets/Bulk",

        "Bwd Bulk Rate Avg":
            "Bwd Avg Bulk Rate",

        # TCP window
        "FWD Init Win Bytes":
            "Init_Win_bytes_forward",

        "Bwd Init Win Bytes":
            "Init_Win_bytes_backward",

        # Forward activity
        "Fwd Act Data Pkts":
            "act_data_pkt_fwd",

        "Fwd Seg Size Min":
            "min_seg_size_forward",
    }

    # ---------------------------------------------------------
    # Apply aliases
    # ---------------------------------------------------------

    renamed_columns = {}

    for live_name, model_name in COLUMN_ALIASES.items():

        if live_name in data.columns:

            # Only rename if the model name does not
            # already exist in the dataframe.

            if model_name not in data.columns:

                renamed_columns[live_name] = model_name

    if renamed_columns:

        print("\nNormalizing CICFlowMeter column names:")

        for old_name, new_name in renamed_columns.items():

            print(
                f"  {old_name}  -->  {new_name}"
            )

        data = data.rename(
            columns=renamed_columns
        )

    # ---------------------------------------------------------
    # 3. Remove connection identifiers
    # ---------------------------------------------------------

    data = data.drop(
        columns=IDENTIFIER_COLUMNS,
        errors="ignore"
    )

    # ---------------------------------------------------------
    # 4. Remove target variable
    # ---------------------------------------------------------

    data = data.drop(
        columns=["Label"],
        errors="ignore"
    )

    # ---------------------------------------------------------
    # 5. Get exact model feature schema
    # ---------------------------------------------------------

    expected_features = list(
        pipeline.feature_names_in_
    )

    print(
        f"\nModel expects {len(expected_features)} features."
    )

    # ---------------------------------------------------------
    # 6. Check for missing features
    # ---------------------------------------------------------

    missing_features = [
        feature
        for feature in expected_features
        if feature not in data.columns
    ]

    if missing_features:

        raise ValueError(
            "\nThe following model features are still missing "
            "from the CICFlowMeter CSV:\n\n"
            + "\n".join(missing_features)
            + "\n\nThis means the live CICFlowMeter output "
              "and the trained model schema are incompatible."
        )

    # ---------------------------------------------------------
    # 7. Identify extra features
    # ---------------------------------------------------------

    extra_features = [
        column
        for column in data.columns
        if column not in expected_features
    ]

    if extra_features:

        print(
            f"\nIgnoring {len(extra_features)} "
            f"extra columns:"
        )

        print(extra_features)

    # ---------------------------------------------------------
    # 8. Select EXACT model features
    #    in EXACT training order
    # ---------------------------------------------------------

    data = data[
        expected_features
    ].copy()

    # ---------------------------------------------------------
    # 9. Convert everything to numeric
    # ---------------------------------------------------------

    for column in data.columns:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    # ---------------------------------------------------------
    # 10. Replace infinity
    # ---------------------------------------------------------

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # ---------------------------------------------------------
    # IMPORTANT
    #
    # Do NOT perform median imputation here.
    #
    # The trained pipeline already performs:
    #
    # SimpleImputer(strategy='median')
    #
    # ---------------------------------------------------------

    print(
        f"\nFinal ML feature matrix: "
        f"{data.shape[0]} rows x "
        f"{data.shape[1]} features"
    )

    return data, label

def preprocess_file(csv_path):
    """
    Load and prepare one CICFlowMeter CSV file.
    """

    # Load trained pipeline
    pipeline = load_model()

    # Load flow CSV
    df = load_flow_csv(csv_path)

    # Prepare features
    X, y = prepare_features(
        df,
        pipeline
    )

    print("\nPreprocessing complete.")

    print(
        f"Original columns: {len(df.columns)}"
    )

    print(
        f"ML features: {X.shape[1]}"
    )

    print(
        f"Rows: {X.shape[0]}"
    )

    if y is not None:

        print("\nLabels:")
        print(
            y.value_counts(
                dropna=False
            )
        )

    return X, y, pipeline


if __name__ == "__main__":

    import sys

    # ---------------------------------------------------------
    # Allow the CSV file to be supplied from the command line.
    #
    # Example:
    #
    # python .\realtime\preprocessor.py
    #     .\flows\live_capture_20260820_090751.pcap_Flow.csv
    # ---------------------------------------------------------

    if len(sys.argv) < 2:

        print(
            "\nUsage:"
        )

        print(
            "python .\\realtime\\preprocessor.py "
            "<flow_csv>"
        )

        print(
            "\nExample:"
        )

        print(
            "python .\\realtime\\preprocessor.py "
            ".\\flows\\live_capture_20260820_090751.pcap_Flow.csv"
        )

        sys.exit(1)

    csv_file = Path(sys.argv[1])

    X, y, pipeline = preprocess_file(
        csv_file
    )

    print("\nFirst five feature rows:")
    print(X.head())

    print("\nFeature data types:")
    print(X.dtypes)

    print("\nExpected model features:")
    print(
        list(
            pipeline.feature_names_in_
        )
    )