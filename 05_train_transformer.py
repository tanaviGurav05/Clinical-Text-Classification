import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

from sklearn.metrics import f1_score, precision_score, recall_score


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"

TRAIN_FILE = "data/processed/train_processed.jsonl"
VAL_FILE = "data/processed/val_processed.jsonl"
LABEL_FILE = "data/processed/label_mapping.json"

OUTPUT_DIR = "models/clinical_bert_smoke_test"

TRAIN_LIMIT = 500
VAL_LIMIT = 100

MAX_LENGTH = 256


# ============================================================
# LOAD LABEL MAPPING
# ============================================================

print("=" * 60)
print("CLINICAL TEXT CLASSIFICATION - TRANSFORMER")
print("=" * 60)

print("\nLoading label mapping...")

with open(LABEL_FILE, "r", encoding="utf-8") as file:
    label_mapping = json.load(file)

label_to_id = label_mapping["label_to_id"]
id_to_label = {
    int(k): v
    for k, v in label_mapping["id_to_label"].items()
}

NUM_LABELS = label_mapping["num_labels"]

print(f"Number of labels: {NUM_LABELS}")


# ============================================================
# LOAD DATA
# ============================================================

def load_jsonl(filename, limit=None):

    records = []

    with open(filename, "r", encoding="utf-8") as file:

        for line in file:

            if limit is not None and len(records) >= limit:
                break

            record = json.loads(line)

            records.append(record)

    return records


print("\nLoading training data...")

train_records = load_jsonl(
    TRAIN_FILE,
    TRAIN_LIMIT
)

print(f"Training records: {len(train_records)}")


print("\nLoading validation data...")

val_records = load_jsonl(
    VAL_FILE,
    VAL_LIMIT
)

print(f"Validation records: {len(val_records)}")


# ============================================================
# CONVERT ICD-9 LABELS TO MULTI-HOT VECTORS
# ============================================================

def create_label_vector(icd_codes):

    vector = np.zeros(
        NUM_LABELS,
        dtype=np.float32
    )

    for code in icd_codes:

        code = str(code)

        if code in label_to_id:

            index = label_to_id[code]

            vector[index] = 1.0

    return vector


# ============================================================
# DATASET CLASS
# ============================================================

class ClinicalDataset(Dataset):

    def __init__(
        self,
        records,
        tokenizer,
        max_length
    ):

        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):

        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        text = record["text"]

        labels = create_label_vector(
            record["icd_codes"]
        )

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )

        item = {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(
                labels,
                dtype=torch.float
            )
        }

        return item


# ============================================================
# LOAD TOKENIZER
# ============================================================

print("\nLoading Bio_ClinicalBERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

print("Tokenizer loaded successfully.")


# ============================================================
# CREATE DATASETS
# ============================================================

print("\nCreating datasets...")

train_dataset = ClinicalDataset(
    train_records,
    tokenizer,
    MAX_LENGTH
)

val_dataset = ClinicalDataset(
    val_records,
    tokenizer,
    MAX_LENGTH
)

print("Datasets created successfully.")


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading Bio_ClinicalBERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    problem_type="multi_label_classification",
    id2label=id_to_label,
    label2id=label_to_id
)

print("Model loaded successfully.")


# ============================================================
# METRICS
# ============================================================

def compute_metrics(eval_pred):

    predictions, labels = eval_pred

    probabilities = 1 / (
        1 + np.exp(-predictions)
    )

    predictions_binary = (
        probabilities >= 0.5
    ).astype(int)

    labels = labels.astype(int)

    precision = precision_score(
        labels,
        predictions_binary,
        average="micro",
        zero_division=0
    )

    recall = recall_score(
        labels,
        predictions_binary,
        average="micro",
        zero_division=0
    )

    f1 = f1_score(
        labels,
        predictions_binary,
        average="micro",
        zero_division=0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

print("\nPreparing training configuration...")

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,

    num_train_epochs=1,

    per_device_train_batch_size=2,

    per_device_eval_batch_size=2,

    gradient_accumulation_steps=2,

    learning_rate=2e-5,

    logging_steps=25,

    eval_strategy="steps",

    eval_steps=100,

    save_strategy="steps",

    save_steps=100,

    save_total_limit=1,

    load_best_model_at_end=False,

    report_to="none",

    fp16=torch.cuda.is_available(),

    dataloader_num_workers=0
)


# ============================================================
# TRAINER
# ============================================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=val_dataset,

    compute_metrics=compute_metrics
)


# ============================================================
# START TRAINING
# ============================================================

print("\n" + "=" * 60)
print("STARTING TRANSFORMER SMOKE TEST")
print("=" * 60)

print(f"\nTraining records : {len(train_dataset)}")
print(f"Validation records: {len(val_dataset)}")
print(f"Number of labels : {NUM_LABELS}")
print(f"Maximum sequence length: {MAX_LENGTH}")

trainer.train()


# ============================================================
# EVALUATION
# ============================================================

print("\n" + "=" * 60)
print("EVALUATING MODEL")
print("=" * 60)

results = trainer.evaluate()

print("\nEvaluation Results:")

for key, value in results.items():

    print(f"{key}: {value}")


# ============================================================
# SAVE MODEL
# ============================================================

print("\nSaving trained model...")

trainer.save_model(OUTPUT_DIR)

tokenizer.save_pretrained(
    OUTPUT_DIR
)

print("\n" + "=" * 60)
print("TRANSFORMER SMOKE TEST COMPLETED")
print("=" * 60)

print("\nModel saved to:")

print(OUTPUT_DIR)