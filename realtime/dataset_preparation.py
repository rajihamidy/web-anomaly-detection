import pandas as pd
import numpy as np
import glob
import os


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_2017_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "CIC-IDS-2017"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "prepared"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# CIC-IDS-2017 FILES
# ============================================================

files_2017 = glob.glob(
    os.path.join(DATASET_2017_DIR, "*.csv")
)

print("=" * 70)
print("CIC-IDS-2017 DATASET PREPARATION")
print("=" * 70)

print(f"\nDataset directory:")
print(DATASET_2017_DIR)

print(f"\nCSV files found: {len(files_2017)}")

for file in files_2017:
    print(" -", os.path.basename(file))


# ============================================================
# LOAD DATASETS
# ============================================================

dataframes = []

for file in files_2017:

    print("\nLoading:")
    print(os.path.basename(file))

    df = pd.read_csv(
        file,
        low_memory=False
    )

    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    # --------------------------------------------------------
    # Remove whitespace from column names
    # --------------------------------------------------------

    df.columns = df.columns.str.strip()

    # --------------------------------------------------------
    # Remove duplicate Fwd Header Length column
    # --------------------------------------------------------

    if "Fwd Header Length.1" in df.columns:
        df = df.drop(
            columns=["Fwd Header Length.1"]
        )

    # --------------------------------------------------------
    # Add source file information
    # --------------------------------------------------------

    df["Source_File"] = os.path.basename(file)

    dataframes.append(df)


# ============================================================
# COMBINE CIC-IDS-2017
# ============================================================

print("\nCombining datasets...")

df = pd.concat(
    dataframes,
    ignore_index=True
)

print("Combined shape:", df.shape)


# ============================================================
# CLEAN COLUMN NAMES
# ============================================================

df.columns = df.columns.str.strip()


# ============================================================
# CHECK LABEL COLUMN
# ============================================================

if "Label" not in df.columns:

    raise ValueError(
        "Label column was not found in CIC-IDS-2017 dataset."
    )


print("\nOriginal labels:")

print(
    df["Label"].value_counts()
)


# ============================================================
# NORMALIZE LABELS
# ============================================================

df["Label"] = (
    df["Label"]
    .astype(str)
    .str.strip()
)


# Everything except BENIGN becomes ATTACK

df["Binary_Label"] = np.where(
    df["Label"].str.upper() == "BENIGN",
    0,
    1
)


# Human-readable version

df["Binary_Class"] = np.where(
    df["Binary_Label"] == 0,
    "BENIGN",
    "ATTACK"
)


# ============================================================
# REMOVE NON-FEATURE COLUMNS
# ============================================================

# Keep original Label for research analysis,
# but do not use it as an ML feature.

non_features = [
    "Label",
    "Binary_Label",
    "Binary_Class",
    "Source_File"
]


feature_columns = [
    column
    for column in df.columns
    if column not in non_features
]


print("\nNumber of ML features:", len(feature_columns))


# ============================================================
# CONVERT FEATURES TO NUMERIC
# ============================================================

print("\nConverting features to numeric...")

for column in feature_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


# ============================================================
# HANDLE INFINITY
# ============================================================

df[feature_columns] = df[
    feature_columns
].replace(
    [np.inf, -np.inf],
    np.nan
)


# ============================================================
# REMOVE INVALID ROWS
# ============================================================

before = len(df)

df = df.dropna(
    subset=feature_columns
)

after = len(df)

print(
    f"\nRemoved {before - after} invalid rows."
)

print(
    f"Remaining rows: {after}"
)


# ============================================================
# REMOVE DUPLICATES
# ============================================================

before = len(df)

df = df.drop_duplicates()

after = len(df)

print(
    f"Removed {before - after} duplicate rows."
)

print(
    f"Remaining rows: {after}"
)


# ============================================================
# DISPLAY CLASS DISTRIBUTION
# ============================================================

print("\nBinary class distribution:")

print(
    df["Binary_Class"].value_counts()
)

print("\nBinary class percentages:")

print(
    df["Binary_Class"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)


# ============================================================
# CREATE ML DATASET
# ============================================================

X = df[feature_columns]

y = df["Binary_Label"]


print("\nFinal ML dataset:")
print("X shape:", X.shape)
print("y shape:", y.shape)


# ============================================================
# SAVE FEATURES
# ============================================================

features_file = os.path.join(
    OUTPUT_DIR,
    "CIC_IDS_2017_features.csv"
)

labels_file = os.path.join(
    OUTPUT_DIR,
    "CIC_IDS_2017_labels.csv"
)

metadata_file = os.path.join(
    OUTPUT_DIR,
    "CIC_IDS_2017_prepared.csv"
)


X.to_csv(
    features_file,
    index=False
)

y.to_csv(
    labels_file,
    index=False
)

df.to_csv(
    metadata_file,
    index=False
)


# ============================================================
# SAVE FEATURE NAMES
# ============================================================

feature_list_file = os.path.join(
    OUTPUT_DIR,
    "feature_names.txt"
)

with open(
    feature_list_file,
    "w",
    encoding="utf-8"
) as f:

    for feature in feature_columns:
        f.write(feature + "\n")


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("DATASET PREPARATION COMPLETE")
print("=" * 70)

print("\nOutput files:")

print(
    features_file
)

print(
    labels_file
)

print(
    metadata_file
)

print(
    feature_list_file
)

print("\nNumber of features:", len(feature_columns))
print("Number of samples:", len(X))

print("\nFinal class distribution:")

print(
    y.value_counts()
)

print("\nFinished.")