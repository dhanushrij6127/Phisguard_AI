
import csv

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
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

TEST_FILE = "datasets/sms/sms_independent_test.csv"
OVERLAP_FILE = "datasets/sms/sms_cleaned_reviewed.csv"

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

# Build training overlap reference
reference_rows = read_csv(OVERLAP_FILE)
extra_rows = read_csv(TRAIN_FILES[1])

training_messages = {
    (row.get("TEXT") or "").strip()
    for row in reference_rows + extra_rows
}

# Prepare development test
rows = read_csv(TEST_FILE)

test_messages = []
actual = []
excluded = 0

for row in rows:
    message = (row.get("TEXT") or "").strip()
    label = normalize_label(row.get("LABEL") or "")

    if not message or not label or message in training_messages:
        excluded += 1
        continue

    test_messages.append(message)
    actual.append(label)

print("Training messages:", len(messages))
print("Development messages:", len(actual))
print("Excluded test rows:", excluded)

# Test SVM configurations
configurations = [
    (0.1, None),
    (0.25, None),
    (0.5, None),
    (1.0, None),
    (2.0, None),
    (0.5, "balanced"),
    (1.0, "balanced"),
    (2.0, "balanced"),
    (5.0, "balanced")
]

results = []

for c_value, class_weight in configurations:

    print("\n" + "=" * 60)
    print(f"Linear SVM | C={c_value} | class_weight={class_weight}")
    print("=" * 60)

    features = FeatureUnion([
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

    model = Pipeline([
        ("tfidf", features),
        ("classifier", LinearSVC(
            C=c_value,
            class_weight=class_weight,
            max_iter=5000
        ))
    ])

    model.fit(messages, targets)
    predicted = model.predict(test_messages)

    accuracy = accuracy_score(actual, predicted)
    macro_f1 = f1_score(
        actual,
        predicted,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    report = classification_report(
        actual,
        predicted,
        labels=LABELS,
        output_dict=True,
        zero_division=0
    )

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nClass recall:")
    for label in LABELS:
        print(f"{label}: {report[label]['recall']:.2%}")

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

    results.append({
        "C": c_value,
        "class_weight": class_weight,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "legitimate_recall": report["legitimate"]["recall"],
        "smishing_recall": report["smishing"]["recall"],
        "spam_recall": report["spam"]["recall"]
    })

print("\n\n========== CONFIGURATION SUMMARY ==========")
print(
    f"{'C':<8}{'Weight':<12}{'Accuracy':<12}"
    f"{'Macro F1':<12}{'Legit R':<12}{'Smish R':<12}{'Spam R':<12}"
)

for result in results:
    print(
        f"{result['C']:<8}"
        f"{str(result['class_weight']):<12}"
        f"{result['accuracy'] * 100:<12.2f}"
        f"{result['macro_f1']:<12.4f}"
        f"{result['legitimate_recall'] * 100:<12.2f}"
        f"{result['smishing_recall'] * 100:<12.2f}"
        f"{result['spam_recall'] * 100:<12.2f}"
    )

print("\nExperiment complete. No model files were saved or modified.")
