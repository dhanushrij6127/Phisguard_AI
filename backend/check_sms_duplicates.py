
import csv
from collections import Counter, defaultdict

DATASET_PATH = "datasets/sms/Dataset_5971.csv"

messages = []
labels = []

with open(DATASET_PATH, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        message = row["TEXT"].strip()
        label = row["LABEL"].strip().lower()

        if not message:
            continue

        if label == "ham":
            label = "legitimate"
        elif label in ["spam", "smishing"]:
            pass
        else:
            continue

        messages.append(message)
        labels.append(label)

print("========== DATASET INSPECTION ==========")

print("Total messages:", len(messages))

print("\nClass distribution:")
for label, count in Counter(labels).items():
    print(label, ":", count)

# Exact duplicate messages
normalized_messages = [
    message.lower().strip() for message in messages
]

counts = Counter(normalized_messages)

duplicate_groups = {
    message: count
    for message, count in counts.items()
    if count > 1
}

print("\nExact duplicate groups:", len(duplicate_groups))
print(
    "Rows belonging to duplicate groups:",
    sum(duplicate_groups.values())
)

# Messages having conflicting labels
label_map = defaultdict(set)

for message, label in zip(normalized_messages, labels):
    label_map[message].add(label)

conflicts = {
    message: category
    for message, category in label_map.items()
    if len(category) > 1
}

print("\nConflicting duplicate messages:", len(conflicts))

for message, categories in list(conflicts.items())[:10]:
    print("\nMessage:", message)
    print("Labels:", categories)

print("\n========== INSPECTION COMPLETE ==========")
