
import csv
import re
from collections import Counter, defaultdict

DATASET_PATH = "datasets/sms/sms_cleaned.csv"

keywords = [
    "payment", "paid", "successful", "successfully",
    "transaction", "bank", "wallet", "refund",
    "cashback", "overdue", "account"
]

counts = Counter()
examples = defaultdict(list)

with open(DATASET_PATH, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        message = row["TEXT"]
        label = row["LABEL"]

        found = [
            word for word in keywords
            if re.search(r"\b" + re.escape(word) + r"\b",
                         message, re.IGNORECASE)
        ]

        if found:
            for word in found:
                counts[(label, word)] += 1

            if len(examples[label]) < 3:
                examples[label].append(message)

print("\n========== KEYWORD COUNTS ==========")

for (label, word), count in sorted(counts.items()):
    print(f"{label:12} | {word:12} | {count}")

print("\n========== THREE EXAMPLES PER CLASS ==========")

for label, messages in examples.items():
    print(f"\n{label.upper()}")

    for message in messages:
        print("-", message)

print("\n========== ANALYSIS COMPLETE ==========")
