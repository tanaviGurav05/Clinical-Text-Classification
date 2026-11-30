import json
import numpy as np
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_DIR = "models/clinical_bert_smoke_test"

VAL_FILE = "data/processed/val_processed.jsonl"

LABEL_FILE = "data/processed/label_mapping.json"

VAL_LIMIT = 100

MAX_LENGTH = 256


# ============================================================
# HEADER
# ============================================================

print("=" * 60)
print("THRESHOLD ANALYSIS FOR MULTI-LABEL CLASSIFICATION")
print("=" * 60)


# ============================================================
# LOAD LABEL MAPPING
# ============================================================

with open(
    LABEL_FILE,
    "r",
    encoding="utf-8"
) as file:

    label_mapping = json.load(file)


label_to_id = label_mapping["label_to_id"]

NUM_LABELS = label_mapping["num_labels"]


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

records = []

with open(
    VAL_FILE,
    "r",
    encoding="utf-8"
) as file:

    for line in file:

        if len(records) >= VAL_LIMIT:
            break

        records.append(
            json.loads(line)
        )


print(f"\nValidation records: {len(records)}")
print(f"Number of labels: {NUM_LABELS}")


# ============================================================
# CREATE LABEL VECTOR
# ============================================================

def create_label_vector(icd_codes):

    vector = np.zeros(
        NUM_LABELS,
        dtype=np.float32
    )

    for code in icd_codes:

        code = str(code)

        if code in label_to_id:

            vector[label_to_id[code]] = 1.0

    return vector


# ============================================================
# LOAD TOKENIZER
# ============================================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR
)


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading trained model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR
)

model.eval()


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

model.to(device)

print(f"Evaluation device: {device}")


# ============================================================
# GENERATE PROBABILITIES
# ============================================================

print("\nGenerating probabilities...")

all_probabilities = []

all_labels = []


with torch.no_grad():

    for index, record in enumerate(records):

        text = record["text"]

        labels = create_label_vector(
            record["icd_codes"]
        )

        encoding = tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        input_ids = encoding[
            "input_ids"
        ].to(device)

        attention_mask = encoding[
            "attention_mask"
        ].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        probabilities = torch.sigmoid(
            outputs.logits
        )

        probabilities = (
            probabilities
            .cpu()
            .numpy()[0]
        )

        all_probabilities.append(
            probabilities
        )

        all_labels.append(
            labels
        )

        if (index + 1) % 20 == 0:

            print(
                f"Processed {index + 1}/{len(records)}"
            )


all_probabilities = np.array(
    all_probabilities
)

all_labels = np.array(
    all_labels
)


# ============================================================
# THRESHOLD TESTING
# ============================================================

print("\n" + "=" * 60)
print("TESTING DIFFERENT CLASSIFICATION THRESHOLDS")
print("=" * 60)

thresholds = [
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50
]


results = []


for threshold in thresholds:

    predictions = (
        all_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        all_labels,
        predictions,
        average="micro",
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        predictions,
        average="micro",
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        predictions,
        average="micro",
        zero_division=0
    )

    predicted_labels = int(
        predictions.sum()
    )

    results.append({
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "predicted_labels": predicted_labels
    })

    print(
        f"\nThreshold: {threshold:.2f}"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall:    {recall:.4f}"
    )

    print(
        f"F1 Score:  {f1:.4f}"
    )

    print(
        f"Predicted labels: {predicted_labels}"
    )


# ============================================================
# FIND BEST THRESHOLD
# ============================================================

best_result = max(
    results,
    key=lambda x: x["f1"]
)


print("\n" + "=" * 60)
print("BEST THRESHOLD")
print("=" * 60)

print(
    f"\nBest threshold: "
    f"{best_result['threshold']:.2f}"
)

print(
    f"Precision: "
    f"{best_result['precision']:.4f}"
)

print(
    f"Recall: "
    f"{best_result['recall']:.4f}"
)

print(
    f"F1 Score: "
    f"{best_result['f1']:.4f}"
)

print(
    f"Predicted labels: "
    f"{best_result['predicted_labels']}"
)


# ============================================================
# SAVE RESULTS
# ============================================================

output = {

    "model": "Bio_ClinicalBERT",

    "validation_records": len(records),

    "threshold_results": results,

    "best_threshold": best_result
}


OUTPUT_FILE = (
    "data/processed/"
    "threshold_analysis.json"
)


with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        output,
        file,
        indent=4
    )


print("\n" + "=" * 60)
print("THRESHOLD ANALYSIS COMPLETED")
print("=" * 60)

print(
    f"\nResults saved to: {OUTPUT_FILE}"
)