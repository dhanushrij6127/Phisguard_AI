import csv
import joblib

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB


CLEANED_PATH = "datasets/sms/sms_cleaned_final.csv"
EXTRA_PATH = "datasets/sms/sms_extra_improved.csv"

MODEL_PATH = "models/sms_naive_bayes_improved_candidate.pkl"


def normalize_label(label):
    label = label.strip().lower()

    mapping = {
        "ham": "legitimate",
        "legitimate": "legitimate",
        "smishing": "smishing",
        "spam": "spam"
    }

    return mapping.get(label)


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


load_dataset(CLEANED_PATH)
cleaned_count = len(messages)

load_dataset(EXTRA_PATH)
extra_count = len(messages) - cleaned_count


print("========== IMPROVED SMS TRAINING DATA ==========")
print("Reviewed original messages:", cleaned_count)
print("Improved supplementary messages:", extra_count)
print("Total messages:", len(messages))

print("\nClass distribution:")
for label in ["legitimate", "smishing", "spam"]:
    print(f"{label}: {labels.count(label)}")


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


print("\nTraining improved candidate model...")
model.fit(messages, labels)

expected_classes = {"legitimate", "smishing", "spam"}
if set(model.classes_) != expected_classes:
    raise ValueError(f"Unexpected classes: {model.classes_}")

joblib.dump(model, MODEL_PATH)

print("\n========== TRAINING COMPLETED ==========")
print("Classes:", list(model.classes_))
print("Training examples:", len(messages))
print("Candidate saved:", MODEL_PATH)
print("\nProduction model was NOT changed.")
