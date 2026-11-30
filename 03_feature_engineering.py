import json
import os
from collections import Counter

PROCESSED_DIR = "data/processed"

TRAIN_FILE = os.path.join(PROCESSED_DIR, "train_processed.jsonl")
VAL_FILE = os.path.join(PROCESSED_DIR, "val_processed.jsonl")
TEST_FILE = os.path.join(PROCESSED_DIR, "test_processed.jsonl")

OUTPUT_FILE = os.path.join(PROCESSED_DIR, "label_statistics.json")


def analyze_labels(filename, split_name):
    print("\n" + "=" * 65)
    print(f"{split_name.upper()} FEATURE ANALYSIS")
    print("=" * 65)

    label_counter = Counter()
    note_lengths = []
    entity_counts = []

    total_records = 0
    total_labels = 0

    with open(filename, "r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            record = json.loads(line)

            total_records += 1

            # -----------------------------
            # Text Feature
            # -----------------------------
            text = record.get("text", "")

            note_lengths.append(len(text))

            # -----------------------------
            # ICD-9 Labels
            # -----------------------------
            icd_codes = record.get("icd_codes", [])

            for code in icd_codes:
                label_counter[code] += 1
                total_labels += 1

            # -----------------------------
            # PHI Entity Feature
            # -----------------------------
            entities = record.get("phi_annotations", [])

            entity_counts.append(len(entities))

    average_labels = (
        total_labels / total_records
        if total_records > 0
        else 0
    )

    average_length = (
        sum(note_lengths) / len(note_lengths)
        if note_lengths
        else 0
    )

    average_entities = (
        sum(entity_counts) / len(entity_counts)
        if entity_counts
        else 0
    )

    print(f"\nTotal records: {total_records:,}")

    print(f"Total ICD-9 labels: {total_labels:,}")

    print(f"Unique ICD-9 labels: {len(label_counter):,}")

    print(f"Average labels per note: {average_labels:.2f}")

    print(f"Average text length: {average_length:.2f} characters")

    print(f"Average PHI entities per note: {average_entities:.2f}")

    print("\nTop 30 ICD-9 labels:")

    for label, count in label_counter.most_common(30):
        percentage = (count / total_records) * 100

        print(
            f"  {label:10s} "
            f"{count:8,} "
            f"({percentage:.2f}%)"
        )

    return {
        "total_records": total_records,
        "total_labels": total_labels,
        "unique_labels": len(label_counter),
        "average_labels_per_note": average_labels,
        "average_text_length": average_length,
        "average_phi_entities": average_entities,
        "label_counts": dict(label_counter)
    }


# ============================================================
# Analyze all dataset splits
# ============================================================

train_stats = analyze_labels(
    TRAIN_FILE,
    "Training"
)

val_stats = analyze_labels(
    VAL_FILE,
    "Validation"
)

test_stats = analyze_labels(
    TEST_FILE,
    "Test"
)


# ============================================================
# Save Statistics
# ============================================================

statistics = {
    "train": train_stats,
    "validation": val_stats,
    "test": test_stats
}

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        statistics,
        file,
        indent=4
    )


# ============================================================
# Create Common Label List
# ============================================================

combined_labels = Counter()

for label, count in train_stats["label_counts"].items():
    combined_labels[label] += count

# Keep labels that occur at least 100 times
common_labels = sorted(
    [
        label
        for label, count in combined_labels.items()
        if count >= 100
    ]
)

labels_file = os.path.join(
    PROCESSED_DIR,
    "common_icd_labels.json"
)

with open(
    labels_file,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        common_labels,
        file,
        indent=4
    )


print("\n" + "=" * 65)
print("FEATURE ENGINEERING COMPLETED")
print("=" * 65)

print(
    f"\nCommon ICD-9 labels (frequency >= 100): "
    f"{len(common_labels):,}"
)

print(f"Statistics saved to: {OUTPUT_FILE}")

print(f"Label list saved to: {labels_file}")