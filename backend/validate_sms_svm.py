
import csv
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

LABELS = ["legitimate", "smishing", "spam"]

TRAIN_FILES = [
    "datasets/sms/sms_cleaned_final.csv",
    "datasets/sms/sms_extra.csv"
]

TEST_FILES = [
    "datasets/sms/sms_independent_test.csv",
    "datasets/sms/sms_unseen_test.csv"
]

MODEL_PATH = "models/sms_linear_svc_calibrated_candidate.pkl"


def read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def normalize_label(label):
    label = label.strip().lower()
    if label == "ham":
        return "legitimate"
    return label if label in LABELS else None


def normalize_message(message):
    return " ".join(message.lower().split())


# Identify messages already used for SVM training
training_set = set()

for path in TRAIN_FILES:
    for row in read_csv(path):
        message = (row.get("TEXT") or "").strip()
        label = normalize_label(row.get("LABEL") or "")

        if message and label:
            training_set.add(normalize_message(message))


# Load the saved calibrated SVM. Do not train again.
print("Loading saved calibrated SVM...")
model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")
print("Supports predict_proba:", hasattr(model, "predict_proba"))
print("Training messages:", len(training_set))


# Evaluate existing test sets
for path in TEST_FILES:

    rows = read_csv(path)

    messages = []
    actual = []
    excluded = 0

    for row in rows:
        message = (row.get("TEXT") or "").strip()
        label = normalize_label(row.get("LABEL") or "")

        if not message or not label:
            excluded += 1
            continue

        if normalize_message(message) in training_set:
            excluded += 1
            continue

        messages.append(message)
        actual.append(label)

    print("\n" + "=" * 65)
    print("TEST FILE:", path)
    print("=" * 65)

    print("Original rows:", len(rows))
    print("Excluded rows:", excluded)
    print("Evaluated messages:", len(messages))

    if not messages:
        print("No eligible messages to evaluate.")
        continue

    predicted = model.predict(messages)

    print(
        f"\nAccuracy: {accuracy_score(actual, predicted) * 100:.2f}%"
    )

    print("\nClassification report:")
    print(classification_report(
        actual,
        predicted,
        labels=LABELS,
        zero_division=0
    ))

    print("Confusion matrix:")
    print(confusion_matrix(
        actual,
        predicted,
        labels=LABELS
    ))

    print("\nMisclassified messages:")

    mistakes = 0

    for message, true, pred in zip(messages, actual, predicted):
        if true != pred:
            mistakes += 1
            print("\nMessage:", message)
            print("Actual:", true.upper())
            print("Predicted:", pred.upper())

    if mistakes == 0:
        print("No misclassified messages.")

print("\nCalibrated SVM validation completed.")
print("No model files were modified.")
