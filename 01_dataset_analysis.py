import json
import os
from collections import Counter

DATA_DIR = "data/raw"

files = {
    "train": "train.jsonl",
    "validation": "val.jsonl",
    "test": "test.jsonl"
}


def analyze_file(split_name, filename):
    path = os.path.join(DATA_DIR, filename)

    print("\n" + "=" * 70)
    print(f"{split_name.upper()} DATASET ANALYSIS")
    print("=" * 70)

    total = 0
    missing = Counter()
    duplicates = set()
    duplicate_count = 0
    text_lengths = []
    label_counter = Counter()
    first_record = None

    with open(path, "r", encoding="utf-8") as f:

        for line in f:
            if not line.strip():
                continue

            record = json.loads(line)

            if first_record is None:
                first_record = record

            total += 1

            # Missing values
            for key, value in record.items():
                if value is None or value == "" or value == []:
                    missing[key] += 1

            # Text analysis
            text = record.get("text", "")

            if text:
                text_lengths.append(len(text))

                # Detect duplicate text
                if text in duplicates:
                    duplicate_count += 1
                else:
                    duplicates.add(text)

            # Possible label fields
            for key in ["icd_codes", "label", "labels", "diagnosis"]:
                if key in record:
                    value = record[key]

                    if isinstance(value, list):
                        for item in value:
                            label_counter[str(item)] += 1
                    elif value:
                        label_counter[str(value)] += 1

    print(f"\nTotal records: {total:,}")

    print("\nColumns:")
    if first_record:
        for column in first_record.keys():
            print(f"  - {column}")

    print("\nMissing values:")
    if missing:
        for key, count in missing.items():
            percentage = (count / total) * 100
            print(f"  {key}: {count:,} ({percentage:.2f}%)")
    else:
        print("  No missing values found.")

    print("\nDuplicate clinical texts:")
    print(f"  {duplicate_count:,}")

    if text_lengths:
        print("\nClinical text statistics:")
        print(f"  Minimum length: {min(text_lengths):,} characters")
        print(f"  Maximum length: {max(text_lengths):,} characters")
        print(f"  Average length: {sum(text_lengths) / len(text_lengths):,.2f} characters")

    if label_counter:
        print("\nTop 20 labels:")
        for label, count in label_counter.most_common(20):
            print(f"  {label}: {count:,}")

    print("\nFirst record:")
    print(json.dumps(first_record, indent=2, ensure_ascii=False))


for split, filename in files.items():
    analyze_file(split, filename)

print("\n" + "=" * 70)
print("DATASET ANALYSIS COMPLETED")
print("=" * 70)