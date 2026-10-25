from pathlib import Path
import pandas as pd

root = Path("datasets/TRUSTLab_merged")

for category in ["API", "Benign", "WebBased"]:
    files = sorted((root / category).glob("*.csv.gz"))
    print("\n" + "=" * 65)
    print("CATEGORY:", category)

    if not files:
        print("No CSV file found.")
        continue

    path = files[0]
    try:
        df = pd.read_csv(path, compression="gzip", nrows=50000, low_memory=False)
    except Exception as exc:
        print("READ ERROR:", exc)
        continue

    print("File:", path.name)
    print("Sample rows:", len(df))
    print("Columns:", len(df.columns))

    for col in ["Timestamp", "Src IP", "Dst IP", "Source File", "Label"]:
        if col not in df.columns:
            print(f"{col}: NOT PRESENT")
            continue

        series = df[col]
        print(f"{col}: present; non-null={series.notna().sum():,}; "
              f"unique-in-sample={series.nunique(dropna=True):,}")

        if col == "Timestamp":
            parsed = pd.to_datetime(series, errors="coerce", utc=True)
            valid = parsed.dropna()
            if not valid.empty:
                print(f"  Parsed timestamp range: {valid.min()} to {valid.max()}")
            else:
                print("  No timestamps parsed successfully.")

        elif col == "Source File":
            print("  Example values:", series.dropna().astype(str).unique()[:5].tolist())

        elif col == "Label":
            print("  Example label counts:")
            print(series.value_counts(dropna=False).head(10).to_string())

print("\nInspection complete. This is a 50,000-row sample per category,")
print("not a complete-dataset uniqueness or independence check.")
