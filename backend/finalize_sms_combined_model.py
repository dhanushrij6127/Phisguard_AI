
import csv
import os
import shutil
import joblib

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB


CLEANED_PATH = "datasets/sms/sms_cleaned_candidate.csv"
EXTRA_PATH = "datasets/sms/sms_extra.csv"

MODEL_PATH = "models/sms_naive_bayes_candidate.pkl"
BACKUP_PATH = "models/sms_naive_bayes_candidate_backup.pkl"


def normalize_label(label):
    label = label.strip().lower()

    label_mapping = {
        "ham": "legitimate",
        "legitimate": "legitimate",
        "smishing": "smishing",
        "spam": "spam"
    }

    if label not in label_mapping:
        return None

    return label_mapping[label]


messages = []
labels = []


def load_dataset(path):

    with open(path, "r", encoding="utf-8-sig", newline="") as file:

        reader = csv.DictReader(file)

        for row in reader:

            message = row["TEXT"].strip()
            label = normalize_label(row["LABEL"])

            if message and label:
                messages.append(message)
                labels.append(label)


# Load cleaned original dataset
load_dataset(CLEANED_PATH)

cleaned_count = len(messages)

# Load supplementary examples
load_dataset(EXTRA_PATH)

extra_count = len(messages) - cleaned_count


print("========== SMS TRAINING DATA ==========")
print("Cleaned original messages:", cleaned_count)
print("Supplementary messages:", extra_count)
print("Total training messages:", len(messages))

print("\nClass distribution:")

for label in ["legitimate", "smishing", "spam"]:
    print(f"{label}: {labels.count(label)}")


# Combined Word + Character TF-IDF model
model = Pipeline([
    ("tfidf", FeatureUnion([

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

    ])),

    ("classifier", MultinomialNB(alpha=0.1))
])


print("\nTraining final SMS model...")

model.fit(messages, labels)


# Verify exactly three classes
expected_classes = {"legitimate", "smishing", "spam"}
actual_classes = set(model.classes_)

if actual_classes != expected_classes:
    raise ValueError(
        f"Unexpected model classes: {model.classes_}"
    )


# Backup existing model before replacing it
if os.path.exists(MODEL_PATH):

    shutil.copy2(MODEL_PATH, BACKUP_PATH)

    print("\nPrevious model backed up:")
    print(BACKUP_PATH)


# Save final model
joblib.dump(model, MODEL_PATH)

print("\n========== FINAL SMS MODEL ==========")
print("Classes:", list(model.classes_))
print("Training examples:", len(messages))
print("Model saved successfully!")
print("Location:", MODEL_PATH)


