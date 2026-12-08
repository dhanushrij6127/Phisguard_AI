
import csv
import os
import re
import joblib

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

DATASETS = [
    "datasets/sms/sms_cleaned_final.csv",
    "datasets/sms/sms_extra.csv",
    "datasets/sms/sms_extra_v2.csv",
    "datasets/sms/sms_extra_v3.csv",
    "datasets/sms/sms_extra_v4.csv"
]

MODEL_PATH = "models/sms_naive_bayes_v4_candidate.pkl"


def normalize_label(label):
    mapping = {
        "ham": "legitimate",
        "legitimate": "legitimate",
        "smishing": "smishing",
        "spam": "spam"
    }
    return mapping.get(label.strip().lower())


def normalize_text(message):
    return re.sub(r"\s+", " ", message.strip().lower())


messages = []
labels = []
seen = {}

for path in DATASETS:
    with open(path, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            message = row["TEXT"].strip()
            label = normalize_label(row["LABEL"])

            if not message or not label:
                continue

            key = normalize_text(message)

            if key in seen:
                if seen[key] != label:
                    raise ValueError(
                        "Conflicting labels for message: " + message
                    )
                continue

            seen[key] = label
            messages.append(message)
            labels.append(label)

print("========== V4 TRAINING DATA ==========")
print("Unique messages:", len(messages))

for label in ["legitimate", "smishing", "spam"]:
    print(f"{label}: {labels.count(label)}")

expected = {"legitimate", "smishing", "spam"}
if set(labels) != expected:
    raise ValueError("Missing one or more classes.")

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

print("\nTraining V4 candidate...")
model.fit(messages, labels)

os.makedirs("models", exist_ok=True)
joblib.dump(model, MODEL_PATH)

print("\n========== V4 CANDIDATE SAVED ==========")
print("Classes:", list(model.classes_))
print("Training examples:", len(messages))
print("Saved to:", MODEL_PATH)
print("Production, V3 and earlier models were not modified.")
