
import csv

file_path = "datasets/sms/sms_label_review.csv"

with open(file_path, "r", encoding="utf-8-sig", newline="") as file:
    rows = list(csv.DictReader(file))

print("\n========== FIRST 30 SMS REVIEW MESSAGES ==========\n")

for i, row in enumerate(rows[270:279], start=271):
    print(f"{i}. [{row['current_label']}]")
    print(row["message"])
    print("-" * 60)

print("\nTotal review messages:", len(rows))
