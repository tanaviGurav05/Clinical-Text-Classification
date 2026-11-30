import json
import os

PROCESSED_DIR = "data/processed"

LABEL_FILE = os.path.join(
    PROCESSED_DIR,
    "common_icd_labels.json"
)

OUTPUT_FILE = os.path.join(
    PROCESSED_DIR,
    "label_mapping.json"
)


# ------------------------------------------------------------
# Load ICD-9 labels
# ------------------------------------------------------------

with open(LABEL_FILE, "r", encoding="utf-8") as file:
    labels = json.load(file)

labels = sorted(labels)

print("=" * 60)
print("TRANSFORMER LABEL PREPARATION")
print("=" * 60)

print(f"\nNumber of ICD-9 labels: {len(labels)}")

print("\nLabel mapping:")

label_to_id = {}

for index, label in enumerate(labels):

    label_to_id[label] = index

    print(f"{index:2d} -> {label}")


# ------------------------------------------------------------
# Create reverse mapping
# ------------------------------------------------------------

id_to_label = {
    str(index): label
    for label, index in label_to_id.items()
}


# ------------------------------------------------------------
# Save mapping
# ------------------------------------------------------------

mapping = {
    "num_labels": len(labels),
    "label_to_id": label_to_id,
    "id_to_label": id_to_label
}

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        mapping,
        file,
        indent=4
    )


print("\n" + "=" * 60)
print("LABEL PREPARATION COMPLETED")
print("=" * 60)

print(f"\nMapping saved to:")
print(OUTPUT_FILE)