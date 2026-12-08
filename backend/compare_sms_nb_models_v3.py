import csv
import os
import re
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

LABELS = ["legitimate", "smishing", "spam"]

MODEL_FILES = {
    "PRODUCTION NAIVE BAYES": "models/sms_naive_bayes.pkl",
    "PREVIOUS CANDIDATE": "models/sms_naive_bayes_candidate.pkl",
    "V2 CANDIDATE": "models/sms_naive_bayes_v2_candidate.pkl",
    "V3 CANDIDATE": "models/sms_naive_bayes_v3_candidate.pkl"
}

TRAIN_FILES = [
    "datasets/sms/Dataset_5971.csv",
    "datasets/sms/sms_cleaned_final.csv",
    "datasets/sms/sms_extra.csv",
    "datasets/sms/sms_extra_v2.csv",
    "datasets/sms/sms_extra_v3.csv"
]

TEST_FILES = [
    "datasets/sms/sms_independent_test.csv",
    "datasets/sms/sms_unseen_test.csv"
]

def normalize_text(message):
    return re.sub(r"\s+", " ", message.strip().lower())

def normalize_label(label):
    label = label.strip().lower()
    if label == "ham":
        return "legitimate"
    return label if label in LABELS else None

def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

# Collect all known training messages to prevent test leakage
training_messages = set()

for path in TRAIN_FILES:
    if not os.path.exists(path):
        print("WARNING: Training dataset not found:", path)
        continue

    for row in read_csv(path):
        message = (row.get("TEXT") or "").strip()
        if message:
            training_messages.add(normalize_text(message))

print("Known training messages:", len(training_messages))

# Load all three saved models
models = {}

for name, path in MODEL_FILES.items():
    if not os.path.exists(path):
        raise FileNotFoundError("Model not found: " + path)

    models[name] = joblib.load(path)
    print("Loaded:", name, "->", path)

# Evaluate every model on exactly the same test messages
for test_path in TEST_FILES:

    if not os.path.exists(test_path):
        print("\nWARNING: Test file not found:", test_path)
        continue

    rows = read_csv(test_path)
    messages = []
    actual = []
    excluded = 0

    for row in rows:
        message = (row.get("TEXT") or "").strip()
        label = normalize_label(row.get("LABEL") or "")

        if not message or not label:
            excluded += 1
            continue

        if normalize_text(message) in training_messages:
            excluded += 1
            continue

        messages.append(message)
        actual.append(label)

    print("\n" + "=" * 75)
    print("TEST FILE:", test_path)
    print("=" * 75)
    print("Original rows:", len(rows))
    print("Excluded rows:", excluded)
    print("Common evaluated messages:", len(messages))

    if not messages:
        print("No eligible test messages. Skipping.")
        continue

    for name, model in models.items():

        predicted = model.predict(messages)

        print("\n" + "-" * 65)
        print(name)
        print("-" * 65)

        accuracy = accuracy_score(actual, predicted)
        print(f"Accuracy: {accuracy * 100:.2f}%")

        print("\nClassification report:")
        print(classification_report(
            actual,
            predicted,
            labels=LABELS,
            zero_division=0
        ))

        print("Confusion matrix (rows = actual, columns = predicted):")
        print(confusion_matrix(
            actual,
            predicted,
            labels=LABELS
        ))

        mistakes = [
            (message, true, pred)
            for message, true, pred in zip(messages, actual, predicted)
            if true != pred
        ]

        print("\nMisclassified messages:", len(mistakes))

        for message, true, pred in mistakes[:10]:
            print("\nMessage:", message)
            print("Actual:", true.upper())
            print("Predicted:", pred.upper())

        if len(mistakes) > 10:
            print("...and", len(mistakes) - 10, "more.")

print("\n========== COMPARISON COMPLETE ==========")
print("No model files were modified.")
print("No production model was replaced.")
