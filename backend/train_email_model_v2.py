
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load original email dataset
data = pd.read_csv("datasets/email/Phishing_Email.csv")

data = data[["Email Text", "Email Type"]].copy()
data.columns = ["Email Text", "label"]

data["label"] = data["label"].map({
    "Safe Email": 0,
    "Phishing Email": 1
})

# Load supplementary dataset
supplement = pd.read_csv("datasets/email/email_supplement.csv")

# Combine datasets
data = pd.concat([data, supplement], ignore_index=True)

# Clean dataset
data = data.dropna(subset=["Email Text", "label"])
data["Email Text"] = data["Email Text"].astype(str).str.strip()
data = data[data["Email Text"] != ""]
data = data.drop_duplicates(subset=["Email Text"])

X = data["Email Text"]
y = data["label"].astype(int)

print("Dataset shape:", data.shape)
print("\nLabel distribution:")
print(y.value_counts())

# Split data into training and validation sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Build the exact same model
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        stop_words="english"
    )),
    ("classifier", LinearSVC(class_weight="balanced"))
])

# Train
print("\nTraining updated email model...")
model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

print("\nUpdated Model Accuracy:",
      round(accuracy_score(y_test, predictions) * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Safe Email", "Phishing Email"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Save separately
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/email_phishing_model_v2.pkl")

print("\nUpdated model saved successfully!")
