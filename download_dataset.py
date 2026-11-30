from huggingface_hub import hf_hub_download
import os
import shutil

DATA_DIR = "data/raw"
os.makedirs(DATA_DIR, exist_ok=True)

files = ["train.jsonl", "val.jsonl", "test.jsonl"]

print("Downloading clinical dataset files...")

for filename in files:
    print(f"\nDownloading {filename}...")

    path = hf_hub_download(
        repo_id="temlm-foundation/Technetium-I",
        filename=filename,
        repo_type="dataset"
    )

    destination = os.path.join(DATA_DIR, filename)

    if not os.path.exists(destination):
        shutil.copy2(path, destination)

    print(f"Saved to: {destination}")

print("\nDataset download completed successfully!")

print("\nFiles in data/raw:")
for file in os.listdir(DATA_DIR):
    size = os.path.getsize(os.path.join(DATA_DIR, file))
    print(f"{file} - {size / (1024 * 1024):.2f} MB")