import json
import os

import numpy as np
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
)

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    hamming_loss,
    roc_auc_score,
    classification_report,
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
print("CLINICAL TEXT CLASSIFICATION - MODEL EVALUATION")
print("=" * 60)


# ============================================================
# LOAD LABEL MAPPING
# ============================================================

print("\nLoading label mapping...")

with open(
    LABEL_FILE,
    "r",
    encoding="utf-8"
) as file:

    label_mapping = json.load(file)


label_to_id = label_mapping["label_to_id"]

id_to_label = {
    int(k): v
    for k, v in label_mapping["id_to_label"].items()
}

NUM_LABELS = label_mapping["num_labels"]

print(f"Number of ICD-9 labels: {NUM_LABELS}")


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

print("\nLoading validation data...")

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


print(f"Validation records: {len(records)}")


# ============================================================
# CREATE LABEL VECTORS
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

print("Model loaded successfully.")


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

model.to(device)

print(f"\nEvaluation device: {device}")


# ============================================================
# PREDICTION
# ============================================================

print("\nGenerating predictions...")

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

        logits = outputs.logits

        probabilities = torch.sigmoid(
            logits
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
# DEFAULT THRESHOLD
# ============================================================

THRESHOLD = 0.5

predictions = (
    all_probabilities >= THRESHOLD
).astype(int)


# ============================================================
# METRICS
# ============================================================

print("\n" + "=" * 60)
print("MODEL EVALUATION RESULTS")
print("=" * 60)


# Micro metrics

micro_precision = precision_score(
    all_labels,
    predictions,
    average="micro",
    zero_division=0
)

micro_recall = recall_score(
    all_labels,
    predictions,
    average="micro",
    zero_division=0
)

micro_f1 = f1_score(
    all_labels,
    predictions,
    average="micro",
    zero_division=0
)


# Macro metrics

macro_precision = precision_score(
    all_labels,
    predictions,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    all_labels,
    predictions,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    all_labels,
    predictions,
    average="macro",
    zero_division=0
)


# Hamming Loss

hamming = hamming_loss(
    all_labels,
    predictions
)


# ROC-AUC

try:

    roc_auc = roc_auc_score(
        all_labels,
        all_probabilities,
        average="macro"
    )

except ValueError:

    roc_auc = 0.0


# ============================================================
# PRINT RESULTS
# ============================================================

print("\nMICRO AVERAGE")
print("-" * 40)

print(
    f"Precision : {micro_precision:.4f}"
)

print(
    f"Recall    : {micro_recall:.4f}"
)

print(
    f"F1 Score  : {micro_f1:.4f}"
)


print("\nMACRO AVERAGE")
print("-" * 40)

print(
    f"Precision : {macro_precision:.4f}"
)

print(
    f"Recall    : {macro_recall:.4f}"
)

print(
    f"F1 Score  : {macro_f1:.4f}"
)


print("\nOTHER METRICS")
print("-" * 40)

print(
    f"Hamming Loss : {hamming:.4f}"
)

print(
    f"Macro ROC-AUC: {roc_auc:.4f}"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("PER-LABEL CLASSIFICATION REPORT")
print("=" * 60)

target_names = [
    id_to_label[i]
    for i in range(NUM_LABELS)
]

report = classification_report(
    all_labels,
    predictions,
    target_names=target_names,
    zero_division=0
)

print(report)


# ============================================================
# SAVE RESULTS
# ============================================================

results = {

    "model": "Bio_ClinicalBERT",

    "task": "Multi-label ICD-9 Classification",

    "num_labels": NUM_LABELS,

    "validation_records": len(records),

    "threshold": THRESHOLD,

    "micro_precision": float(
        micro_precision
    ),

    "micro_recall": float(
        micro_recall
    ),

    "micro_f1": float(
        micro_f1
    ),

    "macro_precision": float(
        macro_precision
    ),

    "macro_recall": float(
        macro_recall
    ),

    "macro_f1": float(
        macro_f1
    ),

    "hamming_loss": float(
        hamming
    ),

    "macro_roc_auc": float(
        roc_auc
    )
}


OUTPUT_FILE = (
    "data/processed/"
    "evaluation_results.json"
)


with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        results,
        file,
        indent=4
    )


print("\n" + "=" * 60)
print("EVALUATION COMPLETED")
print("=" * 60)

print("\nResults saved to:")

print(OUTPUT_FILE)