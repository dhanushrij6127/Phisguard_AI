
import csv
import os
import re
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

# File paths
DATASET_PATH = "datasets/sms/Dataset_5971.csv"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "sms_naive_bayes.pkl")

# Load dataset
messages = []
labels = []

print("\n========== SMS DATASET LOADING ==========")

with open(DATASET_PATH, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        text = row["TEXT"].strip()
        label = row["LABEL"].strip().lower()

        if not text:
            continue

        # Normalize category names
        if label == "ham":
            label = "legitimate"
        elif label == "spam":
            label = "spam"
        elif label == "smishing":
            label = "smishing"
        else:
            continue

        messages.append(text)
        labels.append(label)

print("Total messages:", len(messages))

# Display class distribution
print("\n========== CLASS DISTRIBUTION ==========")

for category in sorted(set(labels)):
    print(category, ":", labels.count(category))

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    messages,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

print("\nTraining messages:", len(X_train))
print("Testing messages:", len(X_test))

# Build TF-IDF + Naive Bayes pipeline
sms_model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=10000,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        MultinomialNB(alpha=0.5)
    )
])

# Train model
print("\n========== TRAINING SMS MODEL ==========")

sms_model.fit(X_train, y_train)

print("Training completed!")

# Predictions
y_pred = sms_model.predict(X_test)

# Evaluation
print("\n========== MODEL EVALUATION ==========")

accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=["legitimate", "spam", "smishing"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        y_pred,
        labels=["legitimate", "spam", "smishing"]
    )
)

# Save model
os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(sms_model, MODEL_PATH)

print("\n========== MODEL SAVED ==========")
print("Saved at:", MODEL_PATH)
