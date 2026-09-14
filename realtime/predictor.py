import sys
from pathlib import Path

import pandas as pd
import joblib

from preprocessor import preprocess_file


PROJECT_ROOT = Path(__file__).parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "web_attack_detection_pipeline.joblib"
)


def predict_file(csv_path):
    """
    Run trained ML model on a CICFlowMeter flow CSV.
    """

    print("\n" + "=" * 70)
    print("REAL-TIME WEB ATTACK DETECTION")
    print("=" * 70)

    # ---------------------------------------------------------
    # Prepare live flow data
    # ---------------------------------------------------------

    X, labels, pipeline = preprocess_file(csv_path)

    # ---------------------------------------------------------
    # ML prediction
    # ---------------------------------------------------------

    predictions = pipeline.predict(X)

    # ---------------------------------------------------------
    # Prediction probabilities
    # ---------------------------------------------------------

    probabilities = pipeline.predict_proba(X)

    classes = pipeline.classes_

    # ---------------------------------------------------------
    # Build results
    # ---------------------------------------------------------

    results = pd.DataFrame()

    results["Prediction"] = predictions

    # Add probability for each class
    for index, class_name in enumerate(classes):

        results[
            f"Probability_{class_name}"
        ] = probabilities[:, index]

    # Maximum confidence
    results["Confidence"] = probabilities.max(axis=1)

    # ---------------------------------------------------------
    # Display results
    # ---------------------------------------------------------

    print("\nPredictions:")
    print(results.to_string(index=False))

    print("\n" + "-" * 70)
    print("PREDICTION SUMMARY")
    print("-" * 70)

    print(
        results["Prediction"]
        .value_counts()
    )

    print("\nAverage confidence:")

    print(
        f"{results['Confidence'].mean():.4f}"
    )

    # ---------------------------------------------------------
    # Save results
    # ---------------------------------------------------------

    output_path = (
        PROJECT_ROOT
        / "flows"
        / "realtime_predictions.csv"
    )

    results.to_csv(
        output_path,
        index=False
    )

    print(
        f"\nPrediction results saved to:"
    )

    print(output_path)

    print("=" * 70)

    return results


if __name__ == "__main__":

    if len(sys.argv) < 2:

        print(
            "\nUsage:"
        )

        print(
            "python .\\realtime\\predictor.py "
            "<flow_csv>"
        )

        print(
            "\nExample:"
        )

        print(
            "python .\\realtime\\predictor.py "
            ".\\flows\\live_capture_20260820_090751.pcap_Flow.csv"
        )

        sys.exit(1)

    csv_file = Path(sys.argv[1])

    if not csv_file.exists():

        print(
            f"\nERROR: File not found:"
        )

        print(csv_file)

        sys.exit(1)

    predict_file(csv_file)