
import json
import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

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

MODEL_DIR = "models/clinical_bert_fast"

VAL_FILE = "data/processed/val_processed.jsonl"

LABEL_FILE = "data/processed/label_mapping.json"

RESULT_FILE = "data/processed/fast_model_threshold_results.json"

VAL_LIMIT = 500

MAX_LENGTH = 128

BATCH_SIZE = 4


# ============================================================
# LOAD LABEL MAPPING
# ============================================================

with open(
    LABEL_FILE,
    "r",
    encoding="utf-8"
) as f:

    label_data = json.load(f)


if "label_to_id" in label_data:

    label_mapping = label_data["label_to_id"]

elif "label2id" in label_data:

    label_mapping = label_data["label2id"]

else:

    label_mapping = label_data


label_mapping = {
    str(k): int(v)
    for k, v in label_mapping.items()
}


id_to_label = {
    v: k
    for k, v in label_mapping.items()
}


NUM_LABELS = len(label_mapping)


# ============================================================
# LOAD VALIDATION DATA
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


print("=" * 70)
print("EVALUATING TRAINED BIO_CLINICALBERT MODEL")
print("=" * 70)

print("\nLoading validation data...")

records = load_jsonl(
    VAL_FILE,
    VAL_LIMIT
)

print(
    f"Validation records: {len(records)}"
)


# ============================================================
# CREATE LABEL VECTOR
# ============================================================

def create_label_vector(icd_codes):

    vector = np.zeros(
        NUM_LABELS,
        dtype=np.float32
    )

    if not isinstance(
        icd_codes,
        list
    ):

        icd_codes = [icd_codes]


    for code in icd_codes:

        code = str(code)

        if code in label_mapping:

            vector[
                label_mapping[code]
            ] = 1.0


    return vector


# ============================================================
# DATASET
# ============================================================

class ClinicalDataset(Dataset):

    def __init__(
        self,
        records,
        tokenizer
    ):

        self.records = records

        self.tokenizer = tokenizer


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

        labels = create_label_vector(
            record.get(
                "icd_codes",
                []
            )
        )


        encoded = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )


        return {
            "input_ids":
                encoded["input_ids"].squeeze(0),

            "attention_mask":
                encoded["attention_mask"].squeeze(0),

            "labels":
                torch.tensor(
                    labels,
                    dtype=torch.float32
                )
        }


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

print("\nLoading trained model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR
)

model.eval()

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

model.to(device)

print(
    f"Device: {device}"
)


# ============================================================
# CREATE DATALOADER
# ============================================================

dataset = ClinicalDataset(
    records,
    tokenizer
)

dataloader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

all_probabilities = []

all_labels = []


with torch.no_grad():

    for batch in dataloader:

        input_ids = batch[
            "input_ids"
        ].to(device)

        attention_mask = batch[
            "attention_mask"
        ].to(device)

        labels = batch[
            "labels"
        ].numpy()


        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )


        logits = outputs.logits


        probabilities = torch.sigmoid(
            logits
        ).cpu().numpy()


        all_probabilities.append(
            probabilities
        )

        all_labels.append(
            labels
        )


probabilities = np.vstack(
    all_probabilities
)

labels = np.vstack(
    all_labels
).astype(int)


print(
    f"Predictions generated: {len(labels)}"
)


# ============================================================
# ROC-AUC
# ============================================================

try:

    roc_auc = roc_auc_score(
        labels,
        probabilities,
        average="macro"
    )

except ValueError:

    roc_auc = 0.0


print(
    f"\nMacro ROC-AUC: {roc_auc:.4f}"
)


# ============================================================
# THRESHOLD ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("THRESHOLD ANALYSIS")
print("=" * 70)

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


best_f1 = -1

best_threshold = 0.50


for threshold in thresholds:

    predictions = (
        probabilities >= threshold
    ).astype(int)


    precision = precision_score(
        labels,
        predictions,
        average="micro",
        zero_division=0
    )


    recall = recall_score(
        labels,
        predictions,
        average="micro",
        zero_division=0
    )


    f1 = f1_score(
        labels,
        predictions,
        average="micro",
        zero_division=0
    )


    hamming = hamming_loss(
        labels,
        predictions
    )


    predicted_labels = int(
        predictions.sum()
    )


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
        f"Hamming:   {hamming:.4f}"
    )

    print(
        f"Predicted labels: {predicted_labels}"
    )


    results.append({

        "threshold":
            threshold,

        "precision":
            precision,

        "recall":
            recall,

        "f1":
            f1,

        "hamming_loss":
            hamming,

        "predicted_labels":
            predicted_labels

    })


    if f1 > best_f1:

        best_f1 = f1

        best_threshold = threshold


# ============================================================
# BEST THRESHOLD
# ============================================================

print("\n" + "=" * 70)
print("BEST THRESHOLD")
print("=" * 70)

print(
    f"Best threshold: {best_threshold:.2f}"
)

print(
    f"Best Micro F1: {best_f1:.4f}"
)


# ============================================================
# SAVE RESULTS
# ============================================================

output = {

    "model":
        MODEL_DIR,

    "validation_records":
        VAL_LIMIT,

    "number_of_labels":
        NUM_LABELS,

    "macro_roc_auc":
        float(roc_auc),

    "best_threshold":
        float(best_threshold),

    "best_micro_f1":
        float(best_f1),

    "threshold_results":
        results
}


with open(
    RESULT_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        output,
        f,
        indent=4
    )


print(
    f"\nResults saved to:"
)

print(
    RESULT_FILE
)


print("\nEvaluation completed successfully.")
