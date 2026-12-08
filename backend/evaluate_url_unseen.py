
import csv
import numpy as np

from pathlib import Path
from collections import Counter
from urllib.parse import urlsplit

from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from url_features import extract_url_features, normalize_url


# STEP 1: Load dataset
ROOT = Path(__file__).resolve().parents[1]
dataset_path = ROOT / "datasets" / "url" / "phishing_url.csv"

print("\nLoading dataset...")

unique_data = {}

with open(dataset_path, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        url = normalize_url(row["URL"])
        label = int(row["label"])

        if url not in unique_data:
            unique_data[url] = label
        elif unique_data[url] != label:
            unique_data[url] = None

unique_data = {
    url: label
    for url, label in unique_data.items()
    if label is not None
}

urls = list(unique_data.keys())
labels = np.array(list(unique_data.values()))

print("Dataset size:", len(urls))
print("Label distribution:", Counter(labels))


# STEP 2: Extract hostname groups
def get_hostname(url):
    hostname = urlsplit(url).hostname or ""
    hostname = hostname.lower()

    if hostname.startswith("www."):
        hostname = hostname[4:]

    return hostname


groups = np.array([get_hostname(url) for url in urls])

print("Unique hostnames:", len(set(groups)))


# STEP 3: Extract features
print("\nExtracting URL features...")

feature_names = list(extract_url_features(urls[0]).keys())

X = np.array([
    [extract_url_features(url)[name] for name in feature_names]
    for url in urls
], dtype=float)

print("Feature shape:", X.shape)


# STEP 4: Split by hostname
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, labels, groups=groups)
)

X_train = X[train_indices]
X_test = X[test_indices]

y_train = labels[train_indices]
y_test = labels[test_indices]

train_groups = set(groups[train_indices])
test_groups = set(groups[test_indices])

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))
print("Training hostnames:", len(train_groups))
print("Testing hostnames:", len(test_groups))

print("Hostname overlap:", len(train_groups.intersection(test_groups)))

if len(set(y_train)) < 2 or len(set(y_test)) < 2:
    raise ValueError("Both classes must exist in training and testing data.")


# STEP 5: Train fresh model
print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Training completed!")


# STEP 6: Evaluate
predictions = model.predict(X_test)

print("\n========== UNSEEN HOST EVALUATION ==========")

print(
    "\nAccuracy:",
    round(accuracy_score(y_test, predictions) * 100, 2),
    "%"
)

print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Phishing", "Legitimate"],
    zero_division=0
))

print("\nConfusion Matrix:")

print(confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
))

print("\nHostname overlap check:", "PASSED" if not train_groups.intersection(test_groups) else "FAILED")

print("\nEvaluation completed. Existing saved model was not modified.")
