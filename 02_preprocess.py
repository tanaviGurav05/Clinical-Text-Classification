import json
import os
import re

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"

os.makedirs(PROCESSED_DIR, exist_ok=True)


def clean_text(text):
    """
    Clean clinical text while preserving important medical information.
    """

    if not text:
        return ""

    # Normalize line breaks
    text = text.replace("\n", " ")

    # Remove excessive whitespace
    text = re.sub(r"\s+", " ", text)

    # Remove leading/trailing spaces
    text = text.strip()

    return text


def process_file(input_file, output_file):

    input_path = os.path.join(RAW_DIR, input_file)
    output_path = os.path.join(PROCESSED_DIR, output_file)

    total = 0
    written = 0

    with open(input_path, "r", encoding="utf-8") as infile, \
         open(output_path, "w", encoding="utf-8") as outfile:

        for line in infile:

            if not line.strip():
                continue

            record = json.loads(line)
            total += 1

            text = clean_text(record.get("text", ""))

            # Skip records with empty text
            if not text:
                continue

            processed_record = {
                "note_id": record.get("note_id"),
                "text": text,
                "icd_codes": record.get("icd_codes", []),
                "phi_annotations": record.get("phi_annotations", []),
                "note_type": record.get("note_type"),
                "quality_score": record.get("quality_score")
            }

            outfile.write(
                json.dumps(
                    processed_record,
                    ensure_ascii=False
                ) + "\n"
            )

            written += 1

    print(f"{input_file}")
    print(f"  Input records: {total:,}")
    print(f"  Processed records: {written:,}")
    print(f"  Saved: {output_path}")


process_file("train.jsonl", "train_processed.jsonl")
process_file("val.jsonl", "val_processed.jsonl")
process_file("test.jsonl", "test_processed.jsonl")

print("\n" + "=" * 60)
print("PREPROCESSING COMPLETED")
print("=" * 60)