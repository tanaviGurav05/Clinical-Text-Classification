
import json
import os
from collections import Counter

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "data/processed/train_processed.jsonl"

OUTPUT_FILE = "data/processed/entity_interpretation_results.json"

LIMIT = 5000


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("MEDICAL ENTITY / PHI INTERPRETATION")
print("=" * 70)

print("\nLoading clinical notes...")

records = []

with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as f:

    for line in f:

        if len(records) >= LIMIT:
            break

        line = line.strip()

        if not line:
            continue

        records.append(
            json.loads(line)
        )


print(
    f"Records loaded: {len(records)}"
)


# ============================================================
# ENTITY ANALYSIS
# ============================================================

entity_counter = Counter()

total_entities = 0

notes_with_entities = 0


for record in records:

    annotations = record.get(
        "phi_annotations",
        []
    )

    if annotations:

        notes_with_entities += 1


    for entity in annotations:

        # Handle dictionary annotation
        if isinstance(entity, dict):

            entity_type = entity.get(
                "entity_type",
                "UNKNOWN"
            )

            entity_text = entity.get(
                "text",
                ""
            )

        else:

            entity_type = "UNKNOWN"

            entity_text = str(entity)


        entity_type = str(
            entity_type
        ).upper()


        entity_counter[
            entity_type
        ] += 1


        total_entities += 1


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("ENTITY STATISTICS")
print("=" * 70)

print(
    f"\nTotal notes analyzed       : {len(records)}"
)

print(
    f"Notes containing entities  : {notes_with_entities}"
)

print(
    f"Total entities detected    : {total_entities}"
)

print(
    f"Unique entity types        : {len(entity_counter)}"
)


print("\nEntity Type Distribution:")

for entity_type, count in entity_counter.most_common():

    percentage = (
        count / total_entities * 100
        if total_entities > 0
        else 0
    )

    print(
        f"{entity_type:20s} "
        f"{count:8d} "
        f"({percentage:.2f}%)"
    )


# ============================================================
# SAMPLE ENTITY INTERPRETATION
# ============================================================

print("\n" + "=" * 70)
print("SAMPLE ENTITY INTERPRETATION")
print("=" * 70)


samples = []

for record in records:

    annotations = record.get(
        "phi_annotations",
        []
    )

    if not annotations:
        continue


    sample_entities = []


    for entity in annotations[:10]:

        if isinstance(entity, dict):

            sample_entities.append({

                "entity_type":
                    entity.get(
                        "entity_type",
                        "UNKNOWN"
                    ),

                "text":
                    entity.get(
                        "text",
                        ""
                    ),

                "start":
                    entity.get(
                        "start",
                        None
                    ),

                "end":
                    entity.get(
                        "end",
                        None
                    )

            })


    if sample_entities:

        samples.append({

            "note_id":
                record.get(
                    "note_id",
                    "unknown"
                ),

            "entities":
                sample_entities

        })


    if len(samples) >= 5:
        break


for index, sample in enumerate(
    samples,
    start=1
):

    print(
        f"\nSample Note {index}: "
        f"{sample['note_id']}"
    )

    for entity in sample["entities"]:

        print(
            f"  {entity['entity_type']:15s} "
            f"-> {entity['text']}"
        )


# ============================================================
# SAVE RESULTS
# ============================================================

results = {

    "records_analyzed":
        len(records),

    "notes_with_entities":
        notes_with_entities,

    "total_entities":
        total_entities,

    "unique_entity_types":
        len(entity_counter),

    "entity_distribution":
        dict(entity_counter),

    "sample_entities":
        samples

}


os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)


with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results,
        f,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("ENTITY INTERPRETATION COMPLETED")
print("=" * 70)

print(
    f"\nResults saved to:"
)

print(
    OUTPUT_FILE
)

