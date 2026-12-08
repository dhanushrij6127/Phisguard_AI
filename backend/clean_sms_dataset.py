
import csv
import os
from collections import defaultdict, Counter

INPUT_PATH = "datasets/sms/Dataset_5971.csv"
OUTPUT_PATH = "datasets/sms/sms_cleaned.csv"

# Group messages by normalized text
message_groups = defaultdict(list)

with open(INPUT_PATH, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        message = row["TEXT"].strip()
        label = row["LABEL"].strip().lower()

        if not message:
            continue

        if label == "ham":
            label = "legitimate"
        elif label not in ["spam", "smishing"]:
            continue

        key = message.lower().strip()

        message_groups[key].append({
            "message": message,
            "label": label
        })

cleaned_records = []
conflict_groups = 0
duplicate_groups = 0

for key, records in message_groups.items():

    unique_labels = {record["label"] for record in records}

    # Exclude groups with conflicting labels
    if len(unique_labels) > 1:
        conflict_groups += 1
        continue

    if len(records) > 1:
        duplicate_groups += 1

    # Keep one copy of consistent messages
    cleaned_records.append(records[0])

# Save cleaned dataset
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8-sig", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["TEXT", "LABEL"]
    )

    writer.writeheader()

    for record in cleaned_records:
        writer.writerow({
            "TEXT": record["message"],
            "LABEL": record["label"]
        })

# Report
distribution = Counter(
    record["label"] for record in cleaned_records
)

print("\n========== SMS DATASET CLEANING ==========")

print("Original records:", sum(len(v) for v in message_groups.values()))
print("Conflicting groups removed:", conflict_groups)
print("Consistent duplicate groups:", duplicate_groups)
print("Cleaned records:", len(cleaned_records))

print("\nCleaned class distribution:")

for label, count in sorted(distribution.items()):
    print(label, ":", count)

print("\nSaved cleaned dataset to:", OUTPUT_PATH)
print("\n========== CLEANING COMPLETE ==========")
