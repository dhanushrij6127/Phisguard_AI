import csv

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

TRAIN_FILES = [
    "datasets/sms/sms_cleaned_final.csv",
    "datasets/sms/sms_extra.csv"
]

OVERLAP_REFERENCE = "datasets/sms/sms_cleaned_reviewed.csv"

TEST_FILES = [
    "datasets/sms/sms_independent_test.csv",
    "datasets/sms/sms_unseen_test.csv"
]

LABELS = ["legitimate", "smishing", "spam"]


def read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def normalize_label(label):
    label = label.strip().lower()
    if label == "ham":
        return "legitimate"
    return label if label in LABELS else None


# Load training data
messages = []
targets = []

for path in TRAIN_FILES:
    for row in read_csv(path):
        message = (row.get("TEXT") or "").strip()
        label = normalize_label(row.get("LABEL") or "")

        if message and label:
            messages.append(message)
            targets.append(label)

if len(messages) != len(set(messages)):
    raise ValueError("Duplicate training messages found.")

# Exclude all training overlaps from development test
reference_rows = read_csv(OVERLAP_REFERENCE)
extra_rows = read_csv(TRAIN_FILES[1])

training_messages = {
    (row.get("TEXT") or "").strip()
    for row in reference_rows + extra_rows
}

print("========== TRAINING DATA ==========")
print("Total messages:", len(messages))

for label in LABELS:
    print(f"{label}: {targets.count(label)}")


def create_features():
    return FeatureUnion([
        ("word", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=10000,
            sublinear_tf=True
        )),
        ("character", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=20000,
            sublinear_tf=True
        ))
    ])


algorithms = {
    "MULTINOMIAL NAIVE BAYES": MultinomialNB(alpha=0.1),
    "LOGISTIC REGRESSION": LogisticRegression(max_iter=2000),
    "LINEAR SVM": LinearSVC(max_iter=5000)
}


# Train each algorithm independently
trained_models = {}

for name, classifier in algorithms.items():
    print(f"\nTraining {name}...")

    model = Pipeline([
        ("tfidf", create_features()),
        ("classifier", classifier)
    ])

    model.fit(messages, targets)
    trained_models[name] = model

print("\nAll algorithms trained successfully!")


# Evaluate on identical test messages
for test_path in TEST_FILES:

    rows = read_csv(test_path)

    test_messages = []
    actual = []
    excluded = 0

    for row in rows:
        message = (row.get("TEXT") or "").strip()
        label = normalize_label(row.get("LABEL") or "")

        if not message or not label:
            excluded += 1
            continue

        if test_path == TEST_FILES[0] and message in training_messages:
            excluded += 1
            continue

        test_messages.append(message)
        actual.append(label)

    print("\n" + "=" * 65)
    print("TEST:", test_path)
    print("Original rows:", len(rows))
    print("Excluded rows:", excluded)
    print("Evaluated messages:", len(actual))
    print("=" * 65)

    for name, model in trained_models.items():

        predicted = model.predict(test_messages)

        print("\n" + "-" * 60)
        print(name)
        print("-" * 60)

        print(
            f"Accuracy: {accuracy_score(actual, predicted) * 100:.2f}%"
        )

        print(
            f"Macro F1: {f1_score(actual, predicted, labels=LABELS, average='macro', zero_division=0):.4f}"
        )

        print("\nClassification Report:")
        print(classification_report(
            actual,
            predicted,
            labels=LABELS,
            zero_division=0
        ))

        print("Confusion Matrix:")
        print(confusion_matrix(
            actual,
            predicted,
            labels=LABELS
        ))

print("\n========== EXPERIMENT COMPLETE ==========")
print("No existing model files were modified.")
