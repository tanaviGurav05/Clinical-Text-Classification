
import json
import os
import numpy as np
import torch

from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    hamming_loss,
    roc_auc_score
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"

TRAIN_FILE = "data/processed/train_processed.jsonl"
VAL_FILE = "data/processed/val_processed.jsonl"
LABEL_FILE = "data/processed/label_mapping.json"

OUTPUT_DIR = "models/clinical_bert_fast"

# Faster CPU-friendly configuration
TRAIN_LIMIT = 2000
VAL_LIMIT = 500

MAX_LENGTH = 128

EPOCHS = 1
BATCH_SIZE = 4
GRADIENT_ACCUMULATION = 2

LEARNING_RATE = 2e-5


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# LOAD LABEL MAPPING
# ============================================================

with open(LABEL_FILE, "r", encoding="utf-8") as f:
    label_mapping_data = json.load(f)


# The label_mapping.json may contain:
# {
#     "label_to_id": {...},
#     "id_to_label": {...}
# }
#
# or:
# {
#     "label2id": {...},
#     "id2label": {...}
# }

if "label_to_id" in label_mapping_data:

    label_mapping = label_mapping_data["label_to_id"]

elif "label2id" in label_mapping_data:

    label_mapping = label_mapping_data["label2id"]

else:

    # If the JSON itself is already label -> ID
    label_mapping = label_mapping_data


# Convert values to integers
label_mapping = {
    str(k): int(v)
    for k, v in label_mapping.items()
}


# Reverse mapping
id_to_label = {
    value: key
    for key, value in label_mapping.items()
}


NUM_LABELS = len(label_mapping)


# ============================================================
# PROJECT INFORMATION
# ============================================================

print("=" * 70)
print("CLINICAL TEXT CLASSIFICATION")
print("Bio_ClinicalBERT Multi-Label ICD-9 Classification")
print("=" * 70)

print(f"\nNumber of ICD-9 labels: {NUM_LABELS}")

print("\nLabel Mapping:")

for label_id in sorted(id_to_label):

    print(
        f"{label_id:2d} -> {id_to_label[label_id]}"
    )


# ============================================================
# LOAD JSONL DATA
# ============================================================

def load_jsonl(file_path, limit=None):

    records = []

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            if limit is not None and len(records) >= limit:
                break

            line = line.strip()

            if not line:
                continue

            records.append(
                json.loads(line)
            )

    return records


# ============================================================
# LOAD TRAINING DATA
# ============================================================

print("\nLoading training data...")

train_records = load_jsonl(
    TRAIN_FILE,
    TRAIN_LIMIT
)

print(
    f"Training records loaded: {len(train_records)}"
)


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

print("\nLoading validation data...")

val_records = load_jsonl(
    VAL_FILE,
    VAL_LIMIT
)

print(
    f"Validation records loaded: {len(val_records)}"
)


# ============================================================
# CREATE MULTI-HOT LABEL VECTOR
# ============================================================

def create_label_vector(icd_codes):

    vector = np.zeros(
        NUM_LABELS,
        dtype=np.float32
    )

    if icd_codes is None:
        return vector

    # Handle possible list format
    if not isinstance(icd_codes, list):

        icd_codes = [icd_codes]

    for code in icd_codes:

        code = str(code)

        if code in label_mapping:

            label_id = label_mapping[code]

            vector[label_id] = 1.0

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

        text = str(
            record.get(
                "text",
                ""
            )
        )

        icd_codes = record.get(
            "icd_codes",
            []
        )


        # Tokenization
        encoded = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )


        # Remove extra batch dimension
        input_ids = encoded[
            "input_ids"
        ].squeeze(0)

        attention_mask = encoded[
            "attention_mask"
        ].squeeze(0)


        # Multi-label target
        labels = torch.tensor(
            create_label_vector(icd_codes),
            dtype=torch.float32
        )


        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }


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

print(
    f"Training dataset : {len(train_dataset)}"
)

print(
    f"Validation dataset: {len(val_dataset)}"
)


# ============================================================
# LOAD BIO_CLINICALBERT
# ============================================================

print("\nLoading Bio_ClinicalBERT model...")

model = AutoModelForSequenceClassification.from_pretrained(

    MODEL_NAME,

    num_labels=NUM_LABELS,

    problem_type="multi_label_classification"
)

print("Model loaded successfully.")


# ============================================================
# METRICS
# ============================================================

def compute_metrics(eval_pred):

    logits, labels = eval_pred


    # Sigmoid converts logits into probabilities
    probabilities = 1 / (
        1 + np.exp(-logits)
    )


    # Standard classification threshold
    predictions = (
        probabilities >= 0.5
    ).astype(int)


    labels = labels.astype(int)


    # --------------------------------------------------------
    # MICRO METRICS
    # --------------------------------------------------------

    precision_micro = precision_score(

        labels,

        predictions,

        average="micro",

        zero_division=0
    )


    recall_micro = recall_score(

        labels,

        predictions,

        average="micro",

        zero_division=0
    )


    f1_micro = f1_score(

        labels,

        predictions,

        average="micro",

        zero_division=0
    )


    # --------------------------------------------------------
    # MACRO METRICS
    # --------------------------------------------------------

    precision_macro = precision_score(

        labels,

        predictions,

        average="macro",

        zero_division=0
    )


    recall_macro = recall_score(

        labels,

        predictions,

        average="macro",

        zero_division=0
    )


    f1_macro = f1_score(

        labels,

        predictions,

        average="macro",

        zero_division=0
    )


    # --------------------------------------------------------
    # HAMMING LOSS
    # --------------------------------------------------------

    hamming = hamming_loss(

        labels,

        predictions
    )


    # --------------------------------------------------------
    # ROC-AUC
    # --------------------------------------------------------

    try:

        roc_auc = roc_auc_score(

            labels,

            probabilities,

            average="macro"
        )

    except ValueError:

        roc_auc = 0.0


    return {

        "micro_precision": precision_micro,

        "micro_recall": recall_micro,

        "micro_f1": f1_micro,

        "macro_precision": precision_macro,

        "macro_recall": recall_macro,

        "macro_f1": f1_macro,

        "hamming_loss": hamming,

        "macro_roc_auc": roc_auc

    }


# ============================================================
# TRAINING ARGUMENTS
# ============================================================

print("\nPreparing training configuration...")

training_args = TrainingArguments(

    output_dir=OUTPUT_DIR,

    num_train_epochs=EPOCHS,

    per_device_train_batch_size=BATCH_SIZE,

    per_device_eval_batch_size=BATCH_SIZE,

    gradient_accumulation_steps=GRADIENT_ACCUMULATION,

    learning_rate=LEARNING_RATE,

    weight_decay=0.01,

    logging_steps=50,

    eval_strategy="epoch",

    save_strategy="epoch",

    save_total_limit=1,

    load_best_model_at_end=False,

    report_to="none",

    fp16=torch.cuda.is_available(),

    dataloader_num_workers=0
)


# ============================================================
# CREATE TRAINER
# ============================================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=val_dataset,

    compute_metrics=compute_metrics
)


# ============================================================
# TRAIN MODEL
# ============================================================

print("\n" + "=" * 70)
print("STARTING TRAINING")
print("=" * 70)

print(
    f"Training records : {TRAIN_LIMIT}"
)

print(
    f"Validation records: {VAL_LIMIT}"
)

print(
    f"Epochs            : {EPOCHS}"
)

print(
    f"Batch size        : {BATCH_SIZE}"
)

print(
    f"Gradient accumulation: {GRADIENT_ACCUMULATION}"
)

print(
    f"Max sequence length: {MAX_LENGTH}"
)

print(
    f"Learning rate     : {LEARNING_RATE}"
)

print(
    f"Device            : "
    f"{'CUDA/GPU' if torch.cuda.is_available() else 'CPU'}"
)

print("\nTraining started...\n")


train_result = trainer.train()


# ============================================================
# EVALUATE MODEL
# ============================================================

print("\n" + "=" * 70)
print("EVALUATING MODEL")
print("=" * 70)

evaluation_results = trainer.evaluate()


print("\nEvaluation Results:")

for key, value in evaluation_results.items():

    if isinstance(
        value,
        (float, int)
    ):

        print(
            f"{key}: {value:.4f}"
        )


# ============================================================
# SAVE MODEL
# ============================================================

print("\nSaving trained model...")

trainer.save_model(
    OUTPUT_DIR
)

tokenizer.save_pretrained(
    OUTPUT_DIR
)

print(
    f"Model saved to: {OUTPUT_DIR}"
)


# ============================================================
# SAVE TRAINING RESULTS
# ============================================================

results_file = (
    "data/processed/"
    "clinical_bert_fast_results.json"
)


results = {

    "model":
        MODEL_NAME,

    "task":
        "Multi-label ICD-9 clinical text classification",

    "num_labels":
        NUM_LABELS,

    "train_records":
        TRAIN_LIMIT,

    "validation_records":
        VAL_LIMIT,

    "max_length":
        MAX_LENGTH,

    "epochs":
        EPOCHS,

    "batch_size":
        BATCH_SIZE,

    "gradient_accumulation":
        GRADIENT_ACCUMULATION,

    "learning_rate":
        LEARNING_RATE,

    "evaluation":
        evaluation_results
}


with open(
    results_file,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results,
        f,
        indent=4
    )


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("TRAINING COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nModel directory:")

print(
    OUTPUT_DIR
)

print("\nResults file:")

print(
    results_file
)

print(
    "\nTransformer training and evaluation completed."
)

