import csv
import os
import re
import joblib

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

DATASETS = [
    "datasets/sms/Dataset_5971_final_candidate.csv",
    "datasets/sms/sms_extra.csv",
    "datasets/sms/sms_extra_v2.csv",
    "datasets/sms/sms_extra_v3.csv"
]

MODEL_PATH = "models/sms_naive_bayes_v5_candidate.pkl"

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

print("========== V3 TRAINING DATA ==========")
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

print("\nTraining V3 candidate...")
model.fit(messages, labels)

os.makedirs("models", exist_ok=True)
joblib.dump(model, MODEL_PATH)

print("\n========== V3 CANDIDATE SAVED ==========")
print("Classes:", list(model.classes_))
print("Training examples:", len(messages))
print("Saved to:", MODEL_PATH)
print("Existing production model was not modified.")

