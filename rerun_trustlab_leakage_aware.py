"""Leakage-aware TRUSTLab web/API flow evaluation.

Run from the project root:
    python rerun_trustlab_leakage_aware.py --root datasets/TRUSTLab_merged --out results/trustlab_web_eval

Evaluation policy:
- Uses capture-date-grouped splits; never randomly splits individual rows.
- Three or more mixed-class dates: chronological train/validation/test.
- Exactly two mixed-class dates: earlier date trains; later date tests
  using a fixed 0.50 threshold.
- Single-class dates are excluded from the primary binary evaluation and logged.
- IP addresses, ports, timestamps, labels and internal metadata are excluded
  from model predictors.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


WEB_PORTS = {80, 443, 3000, 4000, 5000}

DROP_COLUMNS = {
    "Src IP",
    "Dst IP",
    "Source IP",
    "Destination IP",
    "Timestamp",
    "Flow ID",
    "Label",
    "Attack",
    "Class",
    "Category",
    "Family",
    "capture_date",
}

SWAP_PAIRS = [
    ("Tot Fwd Pkts", "Tot Bwd Pkts"),
    ("TotLen Fwd Pkts", "TotLen Bwd Pkts"),
    ("Fwd Pkt Len Max", "Bwd Pkt Len Max"),
    ("Fwd Pkt Len Min", "Bwd Pkt Len Min"),
    ("Fwd Pkt Len Mean", "Bwd Pkt Len Mean"),
    ("Fwd Pkt Len Std", "Bwd Pkt Len Std"),
    ("Fwd IAT Tot", "Bwd IAT Tot"),
    ("Fwd IAT Mean", "Bwd IAT Mean"),
    ("Fwd IAT Std", "Bwd IAT Std"),
    ("Fwd IAT Max", "Bwd IAT Max"),
    ("Fwd IAT Min", "Bwd IAT Min"),
    ("Fwd PSH Flags", "Bwd PSH Flags"),
    ("Fwd URG Flags", "Bwd URG Flags"),
    ("Fwd Header Len", "Bwd Header Len"),
    ("Fwd Pkts/s", "Bwd Pkts/s"),
    ("Fwd Seg Size Avg", "Bwd Seg Size Avg"),
    ("Subflow Fwd Pkts", "Subflow Bwd Pkts"),
    ("Subflow Fwd Byts", "Subflow Bwd Byts"),
    ("Fwd Act Data Pkts", "Bwd Act Data Pkts"),
    ("Fwd Seg Size Min", "Bwd Seg Size Min"),
    ("Fwd Byts/b Avg", "Bwd Byts/b Avg"),
    ("Fwd Pkts/b Avg", "Bwd Pkts/b Avg"),
    ("Fwd Blk Rate Avg", "Bwd Blk Rate Avg"),
    ("Fwd Avg Bytes/Bulk", "Bwd Avg Bytes/Bulk"),
    ("Fwd Avg Packets/Bulk", "Bwd Avg Packets/Bulk"),
    ("Fwd Avg Bulk Rate", "Bwd Avg Bulk Rate"),
]


# ============================================================
# 1. COLUMN HELPERS
# ============================================================

def norm_col(column):
    """Normalize column names."""
    return re.sub(
        r"\s+",
        " ",
        str(column).replace("\ufeff", "")
    ).strip()


def find_col(df, *names):
    """Find a column using case-insensitive matching."""
    lookup = {
        norm_col(column).lower(): column
        for column in df.columns
    }

    for name in names:
        if name.lower() in lookup:
            return lookup[name.lower()]

    return None


# ============================================================
# 2. CSV INGESTION
# ============================================================

def read_file(path, chunksize=250_000):
    """
    Read CSV/CSV.GZ files in chunks as strings.

    Reading as strings avoids pandas mixed-type inference errors.
    Numeric feature conversion is performed after merging the files.
    """

    chunks = []

    for chunk in pd.read_csv(
        path,
        compression="infer",
        dtype=str,
        chunksize=chunksize,
        on_bad_lines="error",
    ):
        chunk.columns = [
            norm_col(column)
            for column in chunk.columns
        ]

        chunks.append(chunk)

    if not chunks:
        return pd.DataFrame()

    return pd.concat(
        chunks,
        ignore_index=True
    )


def convert_numeric_columns(data):
    """
    Convert columns that are predominantly numeric.

    Internal metadata and labels are preserved as non-feature columns.
    """

    protected = {
        "__family",
        "__source_file",
        "__timestamp",
        "__capture_date",
        "__split",
        "__y",
    }

    for column in data.columns:

        if column in protected:
            continue

        converted = pd.to_numeric(
            data[column],
            errors="coerce"
        )

        if converted.notna().mean() >= 0.80:
            data[column] = converted

    return data


# ============================================================
# 3. CANONICAL FLOW DIRECTION
# ============================================================

def canonicalize(df):
    """
    Put flow endpoints in a consistent order.

    Where a direction is reversed, swap the corresponding Fwd/Bwd
    features listed in SWAP_PAIRS.
    """

    df = df.copy()

    src_ip = find_col(
        df,
        "Src IP",
        "Source IP"
    )

    dst_ip = find_col(
        df,
        "Dst IP",
        "Destination IP"
    )

    src_port = find_col(
        df,
        "Src Port",
        "Source Port"
    )

    dst_port = find_col(
        df,
        "Dst Port",
        "Destination Port"
    )

    if not all([src_ip, dst_ip, src_port, dst_port]):
        raise ValueError(
            "Missing endpoint fields required for canonical direction: "
            "source/destination IP and port."
        )

    src = df[src_ip].fillna("").astype(str)
    dst = df[dst_ip].fillna("").astype(str)

    sport = pd.to_numeric(
        df[src_port],
        errors="coerce"
    ).fillna(-1).astype(int)

    dport = pd.to_numeric(
        df[dst_port],
        errors="coerce"
    ).fillna(-1).astype(int)

    flip = (
        (src > dst)
        | ((src == dst) & (sport > dport))
    )

    # Swap IP addresses.
    left = df.loc[flip, src_ip].copy()
    right = df.loc[flip, dst_ip].copy()

    df.loc[flip, src_ip] = right.to_numpy()
    df.loc[flip, dst_ip] = left.to_numpy()

    # Swap ports.
    left = df.loc[flip, src_port].copy()
    right = df.loc[flip, dst_port].copy()

    df.loc[flip, src_port] = right.to_numpy()
    df.loc[flip, dst_port] = left.to_numpy()

    # Swap directional flow features.
    for forward_col, backward_col in SWAP_PAIRS:

        if (
            forward_col in df.columns
            and backward_col in df.columns
        ):
            left = df.loc[flip, forward_col].copy()
            right = df.loc[flip, backward_col].copy()

            df.loc[flip, forward_col] = right.to_numpy()
            df.loc[flip, backward_col] = left.to_numpy()

    return df


# ============================================================
# 4. WEB/API PORT FILTER
# ============================================================

def port_filter(df):
    """
    Retain flows involving configured web/API ports.

    TCP is used when the protocol column clearly identifies TCP.
    Explicit UDP traffic is excluded when TCP cannot be identified.
    """

    src_port = find_col(
        df,
        "Src Port",
        "Source Port"
    )

    dst_port = find_col(
        df,
        "Dst Port",
        "Destination Port"
    )

    if not src_port or not dst_port:
        raise ValueError(
            "Missing source/destination port columns."
        )

    protocol = find_col(
        df,
        "Protocol",
        "Proto"
    )

    p1 = pd.to_numeric(
        df[src_port],
        errors="coerce"
    )

    p2 = pd.to_numeric(
        df[dst_port],
        errors="coerce"
    )

    keep = (
        p1.isin(WEB_PORTS)
        | p2.isin(WEB_PORTS)
    )

    if protocol:

        protocol_numeric = pd.to_numeric(
            df[protocol],
            errors="coerce"
        )

        protocol_text = (
            df[protocol]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        is_tcp = (
            protocol_numeric.eq(6)
            | protocol_text.isin({"tcp", "6", "6.0"})
        )

        is_udp = (
            protocol_numeric.eq(17)
            | protocol_text.str.contains("udp", na=False)
        )

        if is_tcp.any():
            keep &= is_tcp

        elif is_udp.any():
            keep &= ~is_udp

    return df.loc[keep].copy()


# ============================================================
# 5. FAMILY AND METRIC HELPERS
# ============================================================

def get_family(path, root):
    """Use the first directory below the dataset root as the family."""
    relative_path = path.relative_to(root)

    if len(relative_path.parts) > 1:
        return relative_path.parts[0]

    return path.stem.split(".")[0]


def metric_pack(y, predictions, probabilities):
    """Calculate binary classification metrics and confusion counts."""

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    result = {
        "n": int(len(y)),
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "precision": float(
            precision_score(
                y,
                predictions,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y,
                predictions,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y,
                predictions,
                zero_division=0
            )
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "fpr": (
            float(fp / (fp + tn))
            if fp + tn else None
        ),
        "fnr": (
            float(fn / (fn + tp))
            if fn + tp else None
        ),
    }

    if len(np.unique(y)) == 2:
        result["roc_auc"] = float(
            roc_auc_score(y, probabilities)
        )

        result["average_precision"] = float(
            average_precision_score(y, probabilities)
        )

    else:
        result["roc_auc"] = None
        result["average_precision"] = None

    return result


# ============================================================
# 6. MAIN EVALUATION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Leakage-aware TRUSTLab web/API flow evaluation."
    )

    parser.add_argument(
        "--root",
        default="datasets/TRUSTLab_merged"
    )

    parser.add_argument(
        "--out",
        default="results/trustlab_web_eval"
    )

    parser.add_argument(
        "--chunksize",
        type=int,
        default=250_000
    )

    args = parser.parse_args()

    root = Path(args.root)
    output_dir = Path(args.out)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if not root.exists():
        raise SystemExit(
            f"Dataset folder not found: {root.resolve()}"
        )

    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and (
            path.name.lower().endswith(".csv")
            or path.name.lower().endswith(".csv.gz")
        )
    )

    if not files:
        raise SystemExit(
            f"No CSV/CSV.GZ files found under {root.resolve()}"
        )

    frames = []
    audit = []

    # --------------------------------------------------------
    # Read, filter, timestamp and deduplicate individual files.
    # --------------------------------------------------------

    for path in files:

        family = get_family(path, root)
        relative_path = str(path.relative_to(root))

        try:

            df = read_file(
                path,
                args.chunksize
            )

            if df.empty:
                audit.append({
                    "file": relative_path,
                    "family": family,
                    "status": "empty file"
                })
                continue

            raw_rows = len(df)

            timestamp_col = find_col(
                df,
                "Timestamp",
                "Flow Timestamp",
                "DateTime"
            )

            if not timestamp_col:
                raise ValueError(
                    "No timestamp column found; cannot create date split."
                )

            df["__family"] = family
            df["__source_file"] = relative_path

            # The observed TRUSTLab timestamp values are Unix seconds.
            df["__timestamp"] = pd.to_datetime(
                pd.to_numeric(
                    df[timestamp_col],
                    errors="coerce"
                ),
                unit="s",
                errors="coerce",
                utc=True
            )

            df = port_filter(df)
            filtered_rows = len(df)

            if df.empty:
                audit.append({
                    "file": relative_path,
                    "family": family,
                    "raw_rows": raw_rows,
                    "after_webport_tcp_filter": 0,
                    "status": "no matching web/API ports"
                })
                continue

            df = canonicalize(df)

            df["__capture_date"] = (
                df["__timestamp"]
                .dt.strftime("%Y-%m-%d")
            )

            # Rows with invalid timestamps cannot be chronologically split.
            df = df[df["__timestamp"].notna()].copy()

            before_dedup = len(df)

            # Source filename is excluded so duplicate records across files
            # can be identified, while family and timestamp remain preserved.
            dedup_columns = [
                column
                for column in df.columns
                if column != "__source_file"
            ]

            df = df.drop_duplicates(
                subset=dedup_columns,
                keep="first"
            )

            audit.append({
                "file": relative_path,
                "family": family,
                "raw_rows": raw_rows,
                "after_webport_tcp_filter": filtered_rows,
                "before_exact_dedup": before_dedup,
                "after_exact_dedup": len(df),
                "exact_duplicates_removed": (
                    before_dedup - len(df)
                ),
                "unique_capture_dates": sorted(
                    df["__capture_date"]
                    .dropna()
                    .unique()
                    .tolist()
                ),
                "status": (
                    "included"
                    if not df.empty
                    else "no valid timestamp rows"
                )
            })

            if not df.empty:
                frames.append(df)

        except Exception as error:

            audit.append({
                "file": relative_path,
                "family": family,
                "status": "ERROR",
                "error": str(error)
            })

    pd.DataFrame(audit).to_csv(
        output_dir / "dataset_audit.csv",
        index=False
    )

    if not frames:
        raise SystemExit(
            "No usable web/API rows remained. "
            f"See {output_dir / 'dataset_audit.csv'}"
        )

    # --------------------------------------------------------
    # Merge files and remove cross-file duplicates.
    # --------------------------------------------------------

    data = pd.concat(
        frames,
        ignore_index=True,
        sort=False
    )

    global_dedup_columns = [
        column
        for column in data.columns
        if column != "__source_file"
    ]

    rows_before_global_dedup = len(data)

    data = data.drop_duplicates(
        subset=global_dedup_columns,
        keep="first"
    )

    global_duplicates_removed = (
        rows_before_global_dedup - len(data)
    )

    data = data[
        data["__capture_date"].notna()
    ].copy()

    data = convert_numeric_columns(data)

    # Binary target: Benign = 0; other included families = 1.
    data["__y"] = (
        ~data["__family"]
        .astype(str)
        .str.lower()
        .eq("benign")
    ).astype(int)

    all_dates = sorted(
        data["__capture_date"]
        .dropna()
        .unique()
        .tolist()
    )

    # Identify dates that contain both benign and attack examples.
    date_class_counts = (
        data.groupby("__capture_date")["__y"]
        .nunique()
    )

    mixed_dates = sorted(
        date_class_counts[
            date_class_counts == 2
        ].index.tolist()
    )

    single_class_dates = sorted(
        set(all_dates) - set(mixed_dates)
    )

    # Save counts for every date, including dates excluded from evaluation.
    date_count_rows = []

    for capture_date in all_dates:

        date_data = data[
            data["__capture_date"] == capture_date
        ]

        date_count_rows.append({
            "capture_date": capture_date,
            "benign_rows": int(
                (date_data["__y"] == 0).sum()
            ),
            "attack_rows": int(
                (date_data["__y"] == 1).sum()
            ),
            "contains_both_classes": (
                capture_date in mixed_dates
            )
        })

    pd.DataFrame(date_count_rows).to_csv(
        output_dir / "capture_date_class_counts.csv",
        index=False
    )

    # --------------------------------------------------------
    # Leakage-aware chronological date split.
    # --------------------------------------------------------

    if len(mixed_dates) < 2:

        raise SystemExit(
            f"Only {len(mixed_dates)} dates contain both classes: "
            f"{mixed_dates}. A chronological train/test evaluation "
            "cannot be supported by the available filtered data. "
            f"See {output_dir / 'dataset_audit.csv'} and "
            f"{output_dir / 'capture_date_class_counts.csv'}."
        )

    # Only mixed-class dates enter the primary binary evaluation.
    data = data[
        data["__capture_date"].isin(mixed_dates)
    ].copy()

    if len(mixed_dates) >= 3:

        number_of_dates = len(mixed_dates)

        number_train_dates = max(
            1,
            int(np.floor(number_of_dates * 0.60))
        )

        number_validation_dates = max(
            1,
            int(np.floor(number_of_dates * 0.20))
        )

        if (
            number_train_dates + number_validation_dates
            >= number_of_dates
        ):
            number_train_dates = number_of_dates - 2
            number_validation_dates = 1

        train_dates = mixed_dates[
            :number_train_dates
        ]

        validation_dates = mixed_dates[
            number_train_dates:
            number_train_dates + number_validation_dates
        ]

        test_dates = mixed_dates[
            number_train_dates + number_validation_dates:
        ]

    else:

        # Only two mixed-class dates are available.
        # Earlier date = train; later date = test.
        # A fixed threshold avoids tuning on the test set.
        train_dates = [mixed_dates[0]]
        validation_dates = []
        test_dates = [mixed_dates[1]]

    data["__split"] = np.where(
        data["__capture_date"].isin(train_dates),
        "train",
        np.where(
            data["__capture_date"].isin(validation_dates),
            "validation",
            "test"
        )
    )

    # Save the date/family/split counts.
    data[
        [
            "__family",
            "__source_file",
            "__timestamp",
            "__capture_date",
            "__split"
        ]
    ].groupby(
        [
            "__family",
            "__source_file",
            "__capture_date",
            "__split"
        ],
        dropna=False
    ).size().reset_index(
        name="rows"
    ).to_csv(
        output_dir / "date_family_counts.csv",
        index=False
    )

    # --------------------------------------------------------
    # Prepare model features and exclude identifiers.
    # --------------------------------------------------------

    excluded_columns = {
        column.lower()
        for column in DROP_COLUMNS
    }

    excluded_columns.update({
        "src port",
        "dst port",
        "source port",
        "destination port",
        "protocol",
        "proto",
        "__family",
        "__source_file",
        "__timestamp",
        "__capture_date",
        "__split",
        "__y",
    })

    numeric_features = [
        column
        for column in data.columns
        if column.lower() not in excluded_columns
        and pd.api.types.is_numeric_dtype(data[column])
        and data[column].notna().any()
    ]

    # Additional port-name exclusion guard.
    numeric_features = [
        column
        for column in numeric_features
        if not re.search(
            r"(^|\b)(src|dst|source|destination)\s*port(\b|$)",
            column,
            re.IGNORECASE
        )
    ]

    if not numeric_features:
        raise SystemExit(
            "No numeric predictors remain after excluding identifiers and ports."
        )

    train = data[
        data["__split"] == "train"
    ].copy()

    validation = data[
        data["__split"] == "validation"
    ].copy()

    test = data[
        data["__split"] == "test"
    ].copy()

    if (
        train["__y"].nunique() < 2
        or test["__y"].nunique() < 2
    ):
        raise SystemExit(
            "Train/test class check failed: "
            f"train={train['__y'].value_counts().to_dict()}, "
            f"test={test['__y'].value_counts().to_dict()}."
        )

    if (
        not validation.empty
        and validation["__y"].nunique() < 2
    ):
        raise SystemExit(
            "Validation partition lacks both classes: "
            f"{validation['__y'].value_counts().to_dict()}."
        )

    # --------------------------------------------------------
    # Define models.
    # --------------------------------------------------------

    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42
        ),

        "DecisionTree": DecisionTreeClassifier(
            max_depth=20,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42
        ),

        "LogisticRegression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="liblinear",
            random_state=42
        )
    }

    summary = []
    family_rows = []

    # --------------------------------------------------------
    # Train, select threshold and evaluate each model.
    # --------------------------------------------------------

    for model_name, classifier in models.items():

        pipeline_steps = [
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "variance_filter",
                VarianceThreshold()
            )
        ]

        if model_name == "LogisticRegression":
            pipeline_steps.append(
                ("scaler", StandardScaler())
            )

        pipeline_steps.append(
            ("classifier", classifier)
        )

        pipeline = Pipeline(pipeline_steps)

        pipeline.fit(
            train[numeric_features],
            train["__y"]
        )

        # Threshold selection must never use the final test set.
        if not validation.empty:

            validation_probabilities = (
                pipeline.predict_proba(
                    validation[numeric_features]
                )[:, 1]
            )

            thresholds = np.unique(
                np.r_[
                    np.arange(0.05, 0.951, 0.01),
                    0.50
                ]
            )

            threshold_scores = []

            for threshold in thresholds:

                validation_predictions = (
                    validation_probabilities >= threshold
                ).astype(int)

                validation_f1 = f1_score(
                    validation["__y"],
                    validation_predictions,
                    zero_division=0
                )

                threshold_scores.append(
                    (float(validation_f1), float(threshold))
                )

            best_validation_f1, best_threshold = max(
                threshold_scores,
                key=lambda item: (
                    item[0],
                    -abs(item[1] - 0.50)
                )
            )

            threshold_method = "validation F1"

        else:

            # Only two mixed-class dates exist.
            # Keep threshold fixed at 0.50; do not tune against test.
            best_threshold = 0.50
            best_validation_f1 = None

            threshold_method = (
                "fixed 0.50; no separate validation date"
            )

        # Evaluate once on the held-out test date(s).
        test_probabilities = (
            pipeline.predict_proba(
                test[numeric_features]
            )[:, 1]
        )

        test_predictions = (
            test_probabilities >= best_threshold
        ).astype(int)

        metrics = metric_pack(
            test["__y"].to_numpy(),
            test_predictions,
            test_probabilities
        )

        metrics.update({
            "model": model_name,
            "threshold": float(best_threshold),
            "threshold_method": threshold_method,
            "validation_f1_at_threshold": (
                float(best_validation_f1)
                if best_validation_f1 is not None
                else None
            ),
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "test_rows": int(len(test)),
            "train_dates": ";".join(train_dates),
            "validation_dates": ";".join(validation_dates),
            "test_dates": ";".join(test_dates),
            "predictor_count_before_variance_filter": len(
                numeric_features
            )
        })

        summary.append(metrics)

        # ----------------------------------------------------
        # Attack-family-specific metrics.
        # ----------------------------------------------------

        for family in sorted(
            test["__family"].unique()
        ):

            if family.lower() == "benign":
                continue

            subset = test[
                test["__family"].str.lower().eq("benign")
                | test["__family"].eq(family)
            ]

            if (
                subset.empty
                or subset["__y"].nunique() < 2
            ):
                continue

            family_probabilities = (
                pipeline.predict_proba(
                    subset[numeric_features]
                )[:, 1]
            )

            family_predictions = (
                family_probabilities >= best_threshold
            ).astype(int)

            family_metrics = metric_pack(
                subset["__y"].to_numpy(),
                family_predictions,
                family_probabilities
            )

            family_metrics.update({
                "model": model_name,
                "family": family,
                "threshold": float(best_threshold)
            })

            family_rows.append(family_metrics)

        # ----------------------------------------------------
        # Random Forest feature importance.
        # ----------------------------------------------------

        if model_name == "RandomForest":

            variance_filter = pipeline.named_steps[
                "variance_filter"
            ]

            selected_features = np.array(
                numeric_features
            )[variance_filter.get_support()]

            feature_importance = pd.DataFrame({
                "feature": selected_features,
                "gini_importance": classifier.feature_importances_
            }).sort_values(
                "gini_importance",
                ascending=False
            )

            feature_importance.to_csv(
                output_dir / "random_forest_feature_importance.csv",
                index=False
            )

    # --------------------------------------------------------
    # Save evaluation results.
    # --------------------------------------------------------

    pd.DataFrame(summary).to_csv(
        output_dir / "model_comparison.csv",
        index=False
    )

    pd.DataFrame(family_rows).to_csv(
        output_dir / "attack_family_metrics.csv",
        index=False
    )

    evaluation_subset_family_counts = (
        data["__family"].value_counts().to_dict()
    )

    binary_counts = (
        data["__y"].value_counts().to_dict()
    )

    report = {
        "dataset_root": str(root.resolve()),
        "csv_files_discovered": len(files),

        "rows_after_filter_and_dedup_evaluation_subset": int(
            len(data)
        ),

        "global_exact_duplicates_removed": int(
            global_duplicates_removed
        ),

        "web_api_ports_used_for_inclusion": sorted(
            WEB_PORTS
        ),

        "protocol_rule": (
            "TCP when identifiable; otherwise explicitly identified UDP excluded"
        ),

        "all_capture_dates": all_dates,

        "mixed_class_dates_used": mixed_dates,

        "single_class_dates_excluded": single_class_dates,

        "train_dates": train_dates,

        "validation_dates": validation_dates,

        "test_dates": test_dates,

        "split_method": (
            "chronological date-group train/validation/test"
            if validation_dates
            else "chronological two-date train/test with fixed threshold 0.50"
        ),

        "threshold_method": (
            "validation F1"
            if not validation.empty
            else "fixed 0.50; no separate validation date"
        ),

        "class_counts_in_evaluation_subset": (
            evaluation_subset_family_counts
        ),

        "binary_counts_in_evaluation_subset": binary_counts,

        "predictor_count_before_variance_filter": len(
            numeric_features
        ),

        "metrics": (
            "Threshold selected on validation F1; held-out test evaluated once."
            if not validation.empty
            else "Fixed threshold 0.50; no threshold tuning on held-out test date."
        ),

        "models": summary,

        "warnings": [
            (
                "Web/API port filtering is a pragmatic inclusion rule, "
                "not proof of application-layer semantics."
            ),
            (
                "Dates with only one binary class are excluded from the "
                "primary binary evaluation and listed in "
                "capture_date_class_counts.csv."
            ),
            (
                "Two mixed-class dates permit only a limited chronological "
                "holdout, not a full three-way evaluation."
            ),
            (
                "Corrupt or truncated files are logged in dataset_audit.csv "
                "and may affect attack-family coverage."
            ),
            (
                "Per-family metrics use held-out benign rows plus one attack "
                "family; sample sizes differ."
            ),
            (
                "Gini feature importance describes model reliance, "
                "not causation."
            )
        ]
    }

    with open(
        output_dir / "evaluation_report.json",
        "w",
        encoding="utf-8"
    ) as report_file:

        json.dump(
            report,
            report_file,
            indent=2,
            default=str
        )

    print(
        json.dumps(
            {
                "output_directory": str(
                    output_dir.resolve()
                ),

                "audit": str(
                    (output_dir / "dataset_audit.csv").resolve()
                ),

                "capture_date_counts": str(
                    (
                        output_dir
                        / "capture_date_class_counts.csv"
                    ).resolve()
                ),

                "all_dates": all_dates,

                "mixed_class_dates": mixed_dates,

                "train_dates": train_dates,

                "validation_dates": validation_dates,

                "test_dates": test_dates,

                "models": summary,

                "attack_family_metric_rows": len(
                    family_rows
                )
            },
            indent=2
        )
    )


if __name__ == "__main__":
    main()