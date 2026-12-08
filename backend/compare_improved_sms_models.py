import csv
import joblib
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

OLD_MODEL = "models/sms_naive_bayes.pkl"
NEW_MODEL = "models/sms_naive_bayes_improved_candidate.pkl"

LABELS = ["legitimate", "smishing", "spam"]


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def get_message(row):
    return (row.get("TEXT") or row.get("text") or "").strip()


def get_label(row):
    label = (row.get("LABEL") or row.get("label") or "").strip().lower()
    return "legitimate" if label == "ham" else label


training_files = [
    "datasets/sms/sms_cleaned_reviewed.csv",
    "datasets/sms/sms_cleaned_final.csv",
    "datasets/sms/sms_extra.csv",
    "datasets/sms/sms_extra_improved.csv"
]

training_messages = set()

for path in training_files:
    for row in read_csv(path):
        message = get_message(row)
        if message:
            training_messages.add(message.lower())


def evaluate(model, model_name, path, title):
    rows = read_csv(path)
    original_count = len(rows)

    rows = [
        row for row in rows
        if get_message(row)
        and get_message(row).lower() not in training_messages
        and get_label(row) in LABELS
    ]

    messages = [get_message(row) for row in rows]
    actual = [get_label(row) for row in rows]
    predicted = model.predict(messages)

    print("\n" + "=" * 65)
    print(model_name, "-", title)
    print("=" * 65)

    print("Original messages:", original_count)
    print("Excluded rows:", original_count - len(rows))
    print("Evaluated messages:", len(messages))

    if not messages:
        print("No eligible test messages.")
        return

    print(f"Accuracy: {accuracy_score(actual, predicted) * 100:.2f}%")

    print("\nClassification report:")
    print(classification_report(
        actual, predicted, labels=LABELS, zero_division=0
    ))

    print("Confusion matrix:")
    print(confusion_matrix(actual, predicted, labels=LABELS))

    print("\nMisclassified messages:")
    mistakes = 0

    for message, true, pred in zip(messages, actual, predicted):
        if true != pred:
            mistakes += 1
            print(f"\nActual: {true.upper()} | Predicted: {pred.upper()}")
            print("Message:", message)

    if mistakes == 0:
        print("None")


models = [
    ("OLD MODEL", joblib.load(OLD_MODEL)),
    ("IMPROVED CANDIDATE", joblib.load(NEW_MODEL))
]

tests = [
    ("datasets/sms/sms_independent_test.csv", "DEVELOPMENT TEST"),
    ("datasets/sms/sms_unseen_test.csv", "SEPARATE UNSEEN TEST")
]

print("Training messages checked:", len(training_messages))

for model_name, model in models:
    for path, title in tests:
        evaluate(model, model_name, path, title)
