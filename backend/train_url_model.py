
import csv
import joblib
import numpy as np

from pathlib import Path
from collections import Counter

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from url_features import extract_url_features, normalize_url


# STEP 1: Load dataset using built-in CSV module
dataset_path = "datasets/url/phishing_url.csv"

urls = []
labels = []

print("\nLoading dataset...")

with open(dataset_path, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        urls.append(row["URL"])
        labels.append(int(row["label"]))

print("Original dataset size:", len(urls))
print("Label distribution:", Counter(labels))


# STEP 2: Normalize URLs and remove duplicates
print("\nNormalizing URLs...")

unique_data = {}

for url, label in zip(urls, labels):
    normalized_url = normalize_url(url)

    if normalized_url not in unique_data:
        unique_data[normalized_url] = label

    elif unique_data[normalized_url] != label:
        print("Conflicting labels found for:", normalized_url)

        # Do not silently keep an ambiguous URL
        unique_data[normalized_url] = None

unique_data = {
    url: label
    for url, label in unique_data.items()
    if label is not None
}

urls = list(unique_data.keys())
labels = list(unique_data.values())

print("Dataset size after normalization:", len(urls))
print("Updated label distribution:", Counter(labels))


# STEP 3: Extract URL features
print("\nExtracting URL features...")

feature_names = list(
    extract_url_features(urls[0]).keys()
)

X = np.array(
    [
        [extract_url_features(url)[name] for name in feature_names]
        for url in urls
    ],
    dtype=float
)

y = np.array(labels)

print("Feature extraction completed!")
print("Feature shape:", X.shape)


# STEP 4: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# STEP 5: Train Random Forest
print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Model training completed!")


# STEP 6: Evaluate model
# STEP 6: Evaluate model
predictions = model.predict(X_test)

print("\n========== MODEL EVALUATION ==========")

print("\nAccuracy:",
      round(accuracy_score(y_test, predictions) * 100, 2), "%")

# Phishing class is label 0
print("\nPHISHING DETECTION METRICS")

print("Precision:",
      round(precision_score(y_test, predictions, pos_label=0) * 100, 2), "%")

print("Recall:",
      round(recall_score(y_test, predictions, pos_label=0) * 100, 2), "%")

print("F1-Score:",
      round(f1_score(y_test, predictions, pos_label=0) * 100, 2), "%")

print("\nCOMPLETE CLASSIFICATION REPORT")

print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Phishing", "Legitimate"]
))

print("\nCONFUSION MATRIX")

print(confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
))


# STEP 7: Save model
Path("models").mkdir(exist_ok=True)

joblib.dump(
    {
        "model": model,
        "features": feature_names
    },
    "models/url_random_forest.pkl"
)

print("\nModel saved successfully!")
print("Location: models/url_random_forest.pkl")
