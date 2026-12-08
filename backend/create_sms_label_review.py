
import csv
import os

INPUT_FILE = "datasets/sms/sms_cleaned.csv"
OUTPUT_FILE = "datasets/sms/sms_label_review.csv"

keywords = [
    "won", "winner", "prize", "discount",
    "offer", "free", "congratulations",
    "voucher", "sale", "loan", "upgrade",
    "membership", "reward", "gift"
]

review_rows = []

with open(INPUT_FILE, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row_number, row in enumerate(reader, start=2):
        message = row["TEXT"]
        label = row["LABEL"]

        if label == "smishing":
            if any(word in message.lower() for word in keywords):
                review_rows.append({
                    "original_row": row_number,
                    "current_label": label,
                    "review_label": "",
                    "review_status": "PENDING",
                    "message": message
                })

with open(OUTPUT_FILE, "w", encoding="utf-8-sig", newline="") as file:
    fieldnames = [
        "original_row",
        "current_label",
        "review_label",
        "review_status",
        "message"
    ]

    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(review_rows)

print("SMS LABEL REVIEW FILE CREATED")
print("Messages selected:", len(review_rows))
print("Output:", OUTPUT_FILE)
print("Original dataset was not modified.")
