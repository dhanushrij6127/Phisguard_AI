
import csv
from collections import Counter, defaultdict

dataset_path = "datasets/url/phishing_url.csv"

label_counts = Counter()
sample_urls = defaultdict(list)

print("Reading URL dataset...")

with open(dataset_path, "r", encoding="utf-8-sig", newline="") as file:

    reader = csv.DictReader(file)

    print("Dataset columns:", reader.fieldnames)

    for row in reader:

        label = row["label"].strip()
        url = row["URL"].strip()

        label_counts[label] += 1

        if len(sample_urls[label]) < 10:
            sample_urls[label].append(url)


print("\n========== LABEL DISTRIBUTION ==========")

for label, count in label_counts.items():
    print(f"Label {label}: {count} records")


print("\n========== SAMPLE URLS ==========")

for label, urls in sample_urls.items():

    print(f"\nLabel: {label}")

    for url in urls:
        print(url)
