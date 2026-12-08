
import csv
from collections import Counter

DATASET_PATH = "datasets/sms/Dataset_5971.csv"

messages = {
    "legitimate": [],
    "spam": [],
    "smishing": []
}

with open(DATASET_PATH, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        text = row["TEXT"].strip()
        label = row["LABEL"].strip().lower()

        if not text:
            continue

        if label == "ham":
            messages["legitimate"].append(text)
        elif label == "spam":
            messages["spam"].append(text)
        elif label == "smishing":
            messages["smishing"].append(text)

print("========== DATASET DISTRIBUTION ==========")

for label, samples in messages.items():
    print(f"{label}: {len(samples)}")

print("\n========== SPAM EXAMPLES ==========")

for i, message in enumerate(messages["spam"][:15], 1):
    print(f"\n{i}. {message}")

print("\n========== SMISHING EXAMPLES ==========")

for i, message in enumerate(messages["smishing"][:15], 1):
    print(f"\n{i}. {message}")

print("\n========== LEGITIMATE EXAMPLES ==========")

for i, message in enumerate(messages["legitimate"][:10], 1):
    print(f"\n{i}. {message}")
