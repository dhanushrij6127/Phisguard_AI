
import csv
import os
import joblib

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

TRAIN_FILES = [
    "datasets/sms/sms_cleaned_final.csv",
    "datasets/sms/sms_extra.csv"
]

LABELS = {"legitimate", "smishing", "spam"}


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def normalize_label(label):
    label = label.strip().lower()
    if label == "ham":
        return "legitimate"
    return label if label in LABELS else None


messages = []
labels = []

for path in TRAIN_FILES:
    for row in read_csv(path):
        message = (row.get("TEXT") or "").strip()
        label = normalize_label(row.get("LABEL") or "")

        if message and label:
            messages.append(message)
            labels.append(label)


base_model = Pipeline([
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
    ("classifier", LinearSVC(
        C=0.5,
        class_weight="balanced",
        max_iter=5000
    ))
])

model = CalibratedClassifierCV(
    estimator=base_model,
    method="sigmoid",
    cv=5
)

print("Training calibrated Linear SVM...")
print("Training messages:", len(messages))
print("Calibration: sigmoid, 5-fold CV")

model.fit(messages, labels)

os.makedirs("models", exist_ok=True)

output_path = "models/sms_linear_svc_calibrated_candidate.pkl"

joblib.dump(model, output_path)

print("\nCalibration and training completed!")
print("Training messages:", len(messages))
print("Saved candidate:", output_path)
print("Production Naive Bayes model was not modified.")
