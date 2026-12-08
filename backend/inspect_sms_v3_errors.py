import csv
import re
import joblib
import os

MODEL_PATH = "models/sms_naive_bayes_v3_candidate.pkl"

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
    return label if label in ["legitimate", "smishing", "spam"] else None

def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

training_messages = set()

for path in TRAIN_FILES:
    for row in read_csv(path):
        message = (row.get("TEXT") or "").strip()
        if message:
            training_messages.add(normalize_text(message))

model = joblib.load(MODEL_PATH)

print("V3 MODEL CONFIDENCE INSPECTION")
print("Model classes:", list(model.classes_))

for test_path in TEST_FILES:
    if not os.path.exists(test_path):
        continue

    messages = []
    actual = []

    for row in read_csv(test_path):
        message = (row.get("TEXT") or "").strip()
        label = normalize_label(row.get("LABEL") or "")

        if not message or not label:
            continue

        if normalize_text(message) in training_messages:
            continue

        messages.append(message)
        actual.append(label)

    if not messages:
        continue

    predictions = model.predict(messages)
    probabilities = model.predict_proba(messages)

    print("\n" + "=" * 75)
    print("TEST FILE:", test_path)
    print("=" * 75)

    error_count = 0

    for message, true, pred, scores in zip(
        messages, actual, predictions, probabilities
    ):
        if true == pred:
            continue

        error_count += 1
        ranked = sorted(
            zip(model.classes_, scores),
            key=lambda item: item[1],
            reverse=True
        )

        print("\nMessage:", message)
        print("Actual:", true.upper())
        print("Predicted:", pred.upper())

        for label, score in ranked:
            print(f"{label:12}: {score * 100:.2f}%")

        margin = (ranked[0][1] - ranked[1][1]) * 100
        print(f"Top-two confidence difference: {margin:.2f} percentage points")

    print("\nTotal errors:", error_count)

print("\nInspection complete. No model files modified.")
