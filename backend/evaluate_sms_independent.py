
import csv
import re
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

PRODUCTION_MODEL = "models/sms_naive_bayes.pkl"
CANDIDATE_MODEL = "models/sms_naive_bayes_candidate.pkl"

PRODUCTION_DATA = "datasets/sms/sms_cleaned_reviewed.csv"
CANDIDATE_DATA = "datasets/sms/sms_cleaned_candidate.csv"
EXTRA_DATA = "datasets/sms/sms_extra.csv"

TEST_FILES = [
    ("datasets/sms/sms_independent_test.csv",
     "DEVELOPMENT TEST"),

    ("datasets/sms/sms_unseen_test.csv",
     "SEPARATE UNSEEN TEST")
]

LABELS = ["legitimate", "smishing", "spam"]


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def normalize_text(text):
    return re.sub(r"\s+", " ", text.lower().strip())


def get_training_messages(paths):
    messages = set()

    for path in paths:
        for row in read_csv(path):
            text = row.get("TEXT") or row.get("text") or ""

            if text.strip():
                messages.add(normalize_text(text))

    return messages


# Load both models
production_model = joblib.load(PRODUCTION_MODEL)
candidate_model = joblib.load(CANDIDATE_MODEL)

# Identify messages used by either model
production_training = get_training_messages([
    PRODUCTION_DATA,
    EXTRA_DATA
])

candidate_training = get_training_messages([
    CANDIDATE_DATA,
    EXTRA_DATA
])

# Exclude overlap with either training dataset.
# Both models will therefore be evaluated on identical messages.
all_training_messages = production_training | candidate_training

print("Production training messages:", len(production_training))
print("Candidate training messages:", len(candidate_training))
print("Combined unique training messages:", len(all_training_messages))


def evaluate(path, title):

    rows = read_csv(path)

    original_count = len(rows)

    rows = [
        row for row in rows
        if normalize_text(row["TEXT"]) not in all_training_messages
    ]

    messages = [row["TEXT"].strip() for row in rows]
    actual = [row["LABEL"].strip().lower() for row in rows]

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    print("Original messages:", original_count)
    print("Overlapping messages removed:", original_count - len(rows))
    print("Messages evaluated:", len(messages))

    if not messages:
        print("No messages available for evaluation.")
        return

    predictions = {
        "PRODUCTION": production_model.predict(messages),
        "CANDIDATE": candidate_model.predict(messages)
    }

    for name, predicted in predictions.items():

        print("\n----------", name, "----------")

        correct = sum(
            a == p for a, p in zip(actual, predicted)
        )

        print("Correct:", correct)
        print("Incorrect:", len(actual) - correct)
        print(f"Accuracy: {accuracy_score(actual, predicted) * 100:.2f}%")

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

        for message, true, pred in zip(messages, actual, predicted):
            if true != pred:
                print("\nMessage:", message)
                print(
                    f"Actual: {true.upper()} | "
                    f"Predicted: {pred.upper()}"
                )


for path, title in TEST_FILES:
    evaluate(path, title)
