import json
import re
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/clinical_bert_fast"
LABEL_MAPPING_PATH = "data/processed/label_mapping.json"
VAL_FILE = "data/processed/val_processed.jsonl"
OUTPUT_FILE = "data/processed/prediction_results.json"

TOP_K = 5
MAX_LENGTH = 128


# ============================================================
# LOAD LABEL MAPPING
# ============================================================

with open(LABEL_MAPPING_PATH, "r", encoding="utf-8") as f:
    mapping_data = json.load(f)

if "label_to_id" in mapping_data:
    label_to_id = mapping_data["label_to_id"]
elif "label2id" in mapping_data:
    label_to_id = mapping_data["label2id"]
else:
    label_to_id = mapping_data

label_to_id = {
    str(label): int(idx)
    for label, idx in label_to_id.items()
}

id_to_label = {
    idx: label
    for label, idx in label_to_id.items()
}

print("=" * 70)
print("CLINICAL TEXT CLASSIFICATION AND ENTITY INTERPRETATION")
print("=" * 70)

print(f"\nNumber of ICD-9 labels: {len(label_to_id)}")


# ============================================================
# LOAD TOKENIZER AND MODEL
# ============================================================

print("\nLoading Bio_ClinicalBERT model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

print(f"Device: {device}")
print("Model loaded successfully.")


# ============================================================
# LOAD SAMPLE VALIDATION RECORDS
# ============================================================

records = []

with open(VAL_FILE, "r", encoding="utf-8") as f:
    for line in f:
        if len(records) >= 10:
            break

        try:
            record = json.loads(line)

            if record.get("text"):
                records.append(record)

        except json.JSONDecodeError:
            continue


if not records:
    raise RuntimeError("No validation records found.")


# ============================================================
# PHI DETECTION FOR CUSTOM TEXT
# ============================================================

def detect_phi(text):

    entities = []

    # Email
    for match in re.finditer(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        text
    ):
        entities.append({
            "entity_type": "EMAIL",
            "text": match.group(),
            "start": match.start(),
            "end": match.end()
        })

    # Phone
    for match in re.finditer(
        r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b",
        text
    ):
        entities.append({
            "entity_type": "PHONE",
            "text": match.group(),
            "start": match.start(),
            "end": match.end()
        })

    # Dates
    for match in re.finditer(
        r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b",
        text
    ):
        entities.append({
            "entity_type": "DATE",
            "text": match.group(),
            "start": match.start(),
            "end": match.end()
        })

    # Age
    for match in re.finditer(
        r"\b(?:age\s*[:\-]?\s*)?\d{1,3}\s*(?:years?\s*old|yo)\b",
        text,
        re.IGNORECASE
    ):
        entities.append({
            "entity_type": "AGE",
            "text": match.group(),
            "start": match.start(),
            "end": match.end()
        })

    # ID / MRN
    for match in re.finditer(
        r"\b(?:MRN|ID|Patient\s*ID)\s*[:#\-]?\s*[A-Za-z0-9-]+\b",
        text,
        re.IGNORECASE
    ):
        entities.append({
            "entity_type": "ID",
            "text": match.group(),
            "start": match.start(),
            "end": match.end()
        })

    return entities


# ============================================================
# MODEL PREDICTION
# ============================================================

def predict_icd_codes(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.sigmoid(outputs.logits)[0]

    results = []

    for idx, probability in enumerate(probabilities):
        label = id_to_label.get(idx, f"UNKNOWN_{idx}")

        results.append({
            "icd9_code": label,
            "probability": float(probability)
        })

    results.sort(
        key=lambda x: x["probability"],
        reverse=True
    )

    return results


# ============================================================
# DISPLAY PHI ENTITIES
# ============================================================

def display_entities(entities):

    print("\n" + "-" * 70)
    print("PHI ENTITY INTERPRETATION")
    print("-" * 70)

    if not entities:
        print("No detectable PHI entities found.")
        return

    for entity in entities:
        print(
            f"{entity['entity_type']:10s} : "
            f"{entity['text']}"
        )


# ============================================================
# SELECT INPUT
# ============================================================

print("\nSelect input method:")
print("1. Use sample clinical note from validation dataset")
print("2. Enter custom clinical note")

choice = input("\nEnter choice (1/2): ").strip()


if choice == "1":

    print("\nAvailable sample records:")

    for i, record in enumerate(records, start=1):
        preview = record["text"][:100].replace("\n", " ")
        print(f"{i}. {preview}...")

    try:
        sample_number = int(
            input("\nSelect sample number (1-10): ")
        )

        if sample_number < 1 or sample_number > len(records):
            sample_number = 1

    except ValueError:
        sample_number = 1

    selected_record = records[sample_number - 1]

    clinical_text = selected_record["text"]

    phi_entities = selected_record.get(
        "phi_annotations",
        []
    )

    actual_icd_codes = selected_record.get(
        "icd_codes",
        []
    )

    input_type = "validation_dataset"

else:

    print("\nEnter the clinical note.")
    print("Type the complete note and press ENTER.")

    clinical_text = input("\nClinical Note: ").strip()

    if not clinical_text:
        print("No text entered. Exiting.")
        raise SystemExit

    phi_entities = detect_phi(clinical_text)

    actual_icd_codes = []

    selected_record = None

    input_type = "custom"


# ============================================================
# DISPLAY INPUT
# ============================================================

print("\n" + "=" * 70)
print("CLINICAL NOTE")
print("=" * 70)

print(clinical_text)


# ============================================================
# ICD-9 PREDICTION
# ============================================================

print("\n" + "=" * 70)
print("ICD-9 CODE PREDICTIONS")
print("=" * 70)

predictions = predict_icd_codes(clinical_text)

top_predictions = predictions[:TOP_K]

for rank, prediction in enumerate(top_predictions, start=1):

    print(
        f"{rank}. ICD-9: {prediction['icd9_code']:8s} "
        f"Probability: {prediction['probability']:.4f}"
    )


# ============================================================
# ACTUAL LABELS FOR DATASET SAMPLE
# ============================================================

if actual_icd_codes:

    print("\n" + "-" * 70)
    print("ACTUAL ICD-9 LABELS IN DATASET")
    print("-" * 70)

    print(", ".join(actual_icd_codes))


# ============================================================
# ENTITY INTERPRETATION
# ============================================================

display_entities(phi_entities)


# ============================================================
# ENTITY SUMMARY
# ============================================================

entity_summary = {}

for entity in phi_entities:

    entity_type = entity.get(
        "entity_type",
        "UNKNOWN"
    )

    entity_summary[entity_type] = (
        entity_summary.get(entity_type, 0) + 1
    )


print("\n" + "-" * 70)
print("ENTITY SUMMARY")
print("-" * 70)

if entity_summary:

    for entity_type, count in sorted(
        entity_summary.items(),
        key=lambda x: x[1],
        reverse=True
    ):
        print(
            f"{entity_type:10s} : {count}"
        )

else:
    print("No entities detected.")


# ============================================================
# INTERPRETATION SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("INTERPRETATION SUMMARY")
print("=" * 70)

print(
    "\nThe Bio_ClinicalBERT model analyzed the clinical note "
    "and generated probability scores for 30 ICD-9 diagnostic labels."
)

print(
    f"The top {TOP_K} ICD-9 predictions are displayed based on "
    "their model probability scores."
)

print(
    f"\nThe entity interpretation component identified "
    f"{len(phi_entities)} PHI entities."
)

if entity_summary:

    print(
        "Detected PHI categories include: "
        + ", ".join(entity_summary.keys())
    )

print(
    "\nNote: This is an academic demonstration using a "
    "synthetic clinical dataset. The predictions are not "
    "intended for real clinical decision-making."
)


# ============================================================
# SAVE RESULTS
# ============================================================

result = {
    "input_type": input_type,
    "clinical_text": clinical_text,
    "top_icd_predictions": top_predictions,
    "all_icd_probabilities": predictions,
    "actual_icd_codes": actual_icd_codes,
    "phi_entities": phi_entities,
    "entity_summary": entity_summary
}

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        result,
        f,
        indent=4,
        ensure_ascii=False
    )


print("\n" + "=" * 70)
print("PREDICTION COMPLETED")
print("=" * 70)

print(
    f"\nResults saved to:\n{OUTPUT_FILE}"
)