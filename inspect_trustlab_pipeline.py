
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent
MODEL_PATH = (
    ROOT / "models" / "trustlab_rf_independent_pipeline.joblib"
)
SCHEMA_PATH = (
    ROOT / "models" / "trustlab_rf_independent_schema.json"
)


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    model = joblib.load(MODEL_PATH)

    print("=" * 65)
    print("TRUSTLAB PIPELINE INSPECTION")
    print("=" * 65)

    print("\nPipeline type:")
    print(type(model).__name__)

    print("\nPipeline configuration:")
    print(model)

    print("\nPipeline steps:")
    if hasattr(model, "named_steps"):
        for name, step in model.named_steps.items():
            print(f"\nStep: {name}")
            print("Class:", type(step).__name__)

            if hasattr(step, "statistics_"):
                print("Imputer statistics:", step.statistics_)

            if hasattr(step, "variances_"):
                print("Variance filter:", step.variances_)

            if hasattr(step, "get_support"):
                try:
                    print(
                        "Selected feature count:",
                        int(step.get_support().sum())
                    )
                except (AttributeError, TypeError, ValueError):
                    pass

            if hasattr(step, "n_features_in_"):
                print(
                    "Input feature count:",
                    step.n_features_in_
                )

            if hasattr(step, "feature_names_in_"):
                print(
                    "Input feature names:",
                    list(step.feature_names_in_)
                )

            if hasattr(step, "feature_importances_"):
                print("\nTop 15 feature importances:")
                importances = step.feature_importances_

                names = getattr(
                    step,
                    "feature_names_in_",
                    None
                )

                if names is not None and len(names) == len(importances):
                    ranking = sorted(
                        zip(names, importances),
                        key=lambda item: item[1],
                        reverse=True,
                    )

                    for name, importance in ranking[:15]:
                        print(f"{name}: {importance:.6f}")
                else:
                    print(
                        "Importances available, but feature names "
                        "are not exposed at this step."
                    )

    print("\nModel classes:")
    print(getattr(model, "classes_", "Not exposed at pipeline level"))

    if SCHEMA_PATH.exists():
        print("\nSchema feature count:")
        import json

        with open(SCHEMA_PATH, "r", encoding="utf-8") as file:
            schema = json.load(file)

        print(len(schema.get("input_features", [])))

    print("\nInspection complete. No files were modified.")


if __name__ == "__main__":
    main()
