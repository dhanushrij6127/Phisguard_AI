
import csv
import joblib
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

OLD_MODEL = "models/sms_naive_bayes.pkl"
NEW_MODEL = "models/sms_naive_bayes_candidate.pkl"

LABELS = ["legitimate", "smishing", "spam"]


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def get_message(row):
    return (row.get("TEXT") or row.get("text") or "").strip()


def get_label(row):
    label = (row.get("LABEL") or row.get("label") or "").strip().lower()
    return "legitimate" if label == "ham" else label


# Collect messages used to train EITHER model.
old_training = read_csv("datasets/sms/sms_cleaned_reviewed.csv")
candidate_training = read_csv("datasets/sms/sms_cleaned_final.csv")
extra_training = read_csv("datasets/sms/sms_extra.csv")

training_messages = {
    get_message(row)
    for row in old_training + candidate_training + extra_training
    if get_message(row)
}


def evaluate(model, model_name, path, title):
    rows = read_csv(path)

    # Remove messages that either model has already seen.
    original_count = len(rows)
    rows = [
        row for row in rows
        if get_message(row)
        and get_message(row) not in training_messages
        and get_label(row) in LABELS
    ]

    messages = [get_message(row) for row in rows]
    actual = [get_label(row) for row in rows]
    predicted = model.predict(messages)

    print("\n" + "=" * 65)
    print(model_name, "-", title)
    print("=" * 65)

    print("Original messages:", original_count)
    print("Excluded training overlaps / invalid rows:", original_count - len(rows))
    print("Evaluated messages:", len(messages))
    print(f"Accuracy: {accuracy_score(actual, predicted) * 100:.2f}%")

    print("\nClassification report:")
    print(classification_report(
        actual,
        predicted,
        labels=LABELS,
        zero_division=0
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
    ("CANDIDATE MODEL", joblib.load(NEW_MODEL))
]

tests = [
    (
        "datasets/sms/sms_independent_test.csv",
        "DEVELOPMENT TEST"
    ),
    (
        "datasets/sms/sms_unseen_test.csv",
        "SEPARATE UNSEEN TEST"
    )
]

for model_name, model in models:
    for path, title in tests:
        evaluate(model, model_name, path, title)
