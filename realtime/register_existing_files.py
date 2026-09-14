from pathlib import Path
import pandas as pd

from detection_database import DetectionDatabase


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FLOWS_DIR = PROJECT_ROOT / "flows"


def main():
    db = DetectionDatabase()

    flow_files = sorted(
        FLOWS_DIR.glob("*_Flow.csv"),
        key=lambda f: f.stat().st_mtime
    )

    print("=" * 70)
    print("REGISTERING EXISTING PROCESSED FLOW FILES")
    print("=" * 70)

    registered = 0
    already_registered = 0
    failed = 0

    for flow_file in flow_files:

        if db.is_file_processed(flow_file.name):
            print(f"ALREADY REGISTERED: {flow_file.name}")
            already_registered += 1
            continue

        try:
            df = pd.read_csv(flow_file)

            if "Prediction" not in df.columns:
                print(
                    f"SKIPPED: {flow_file.name} "
                    f"(no Prediction column)"
                )
                failed += 1
                continue

            detection_count = len(df)

            attack_count = int(
                (df["Prediction"] == 1).sum()
            )

            db.mark_file_processed(
                flow_file.name,
                detection_count=detection_count,
                attack_count=attack_count,
            )

            print(
                f"REGISTERED: {flow_file.name} | "
                f"flows={detection_count} | "
                f"attacks={attack_count}"
            )

            registered += 1

        except Exception as exc:
            print(f"FAILED: {flow_file.name}")
            print(exc)
            failed += 1

    print("\n" + "=" * 70)
    print("REGISTRATION SUMMARY")
    print("=" * 70)

    print(f"Files found       : {len(flow_files)}")
    print(f"Registered        : {registered}")
    print(f"Already registered: {already_registered}")
    print(f"Failed            : {failed}")

    print("\nDatabase processed-file summary:")
    print(db.processed_files_summary())


if __name__ == "__main__":
    main()