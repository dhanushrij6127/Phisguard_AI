
import csv
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

DATASET_PATH = "datasets/sms/Dataset_5971.csv"
MODEL_PATH = "models/sms_naive_bayes.pkl"

messages = []
labels = []

with open(DATASET_PATH, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        message = row["TEXT"].strip()
        label = row["LABEL"].strip().lower()

        if not message:
            continue

        if label == "ham":
            normalized_label = "legitimate"
        elif label == "spam":
            normalized_label = "spam"
        elif label == "smishing":
            normalized_label = "smishing"
        else:
            continue

        messages.append(message)
        labels.append(normalized_label)

# Same reproducible split used during validation
X_train, X_test, y_train, y_test = train_test_split(
    messages,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

# Final model with selected alpha
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=10000,
        sublinear_tf=True
    )),
    ("classifier", MultinomialNB(alpha=0.1))
])

print("Training final SMS model...")

model.fit(X_train, y_train)

# Evaluate on untouched test set
predictions = model.predict(X_test)

print("\n========== FINAL SMS MODEL RESULTS ==========")
print("Alpha: 0.1")
print(f"Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("Confusion Matrix:")
print(confusion_matrix(
    y_test,
    predictions,
    labels=["legitimate", "spam", "smishing"]
))

# Save final model
os.makedirs("models", exist_ok=True)
joblib.dump(model, MODEL_PATH)

print("\nFinal model saved:", MODEL_PATH)
