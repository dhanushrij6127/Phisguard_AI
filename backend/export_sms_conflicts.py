
import csv
from collections import defaultdict

DATASET_PATH = "datasets/sms/Dataset_5971.csv"
OUTPUT_PATH = "datasets/sms/sms_label_conflicts.csv"

conflicts = defaultdict(list)

with open(DATASET_PATH, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        message = row["TEXT"].strip()
        label = row["LABEL"].strip().lower()

        if not message:
            continue

        if label == "ham":
            normalized_label = "legitimate"
        elif label in ["spam", "smishing"]:
            normalized_label = label
        else:
            continue

        key = message.lower().strip()

        conflicts[key].append({
            "message": message,
            "label": normalized_label
        })

conflicting_records = []

for key, records in conflicts.items():
    labels = {record["label"] for record in records}

    if len(labels) > 1:
        for record in records:
            conflicting_records.append(record)

with open(OUTPUT_PATH, "w", encoding="utf-8-sig", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["message", "label"]
    )

    writer.writeheader()
    writer.writerows(conflicting_records)

print("Conflicting records exported:", len(conflicting_records))
print("Saved to:", OUTPUT_PATH)

