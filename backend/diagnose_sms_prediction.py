
import csv
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity

DATASET_PATH = "datasets/sms/Dataset_5971.csv"
MODEL_PATH = "models/sms_naive_bayes.pkl"

message = (
    "Congratulations! You are selected for a special offer. "
    "Get 70% discount on all products today. "
    "Shop now and enjoy this limited-time deal!"
)

# Load dataset
messages = []
labels = []

with open(DATASET_PATH, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        text = row["TEXT"].strip()
        label = row["LABEL"].strip().lower()

        if not text:
            continue

        if label == "ham":
            normalized = "legitimate"
        elif label == "spam":
            normalized = "spam"
        elif label == "smishing":
            normalized = "smishing"
        else:
            continue

        messages.append(text)
        labels.append(normalized)

# Recreate the training split
X_train, X_test, y_train, y_test = train_test_split(
    messages,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

# Load trained model
model = joblib.load(MODEL_PATH)

vectorizer = model.named_steps["tfidf"]
classifier = model.named_steps["classifier"]

# Transform promotional message
X = vectorizer.transform([message])

print("========== MODEL PREDICTION ==========")
print("Prediction:", model.predict([message])[0])

probabilities = model.predict_proba([message])[0]

for label, probability in zip(classifier.classes_, probabilities):
    print(f"{label}: {probability * 100:.2f}%")

# Inspect important active features
feature_names = vectorizer.get_feature_names_out()
feature_log_probs = classifier.feature_log_prob_

active = X.toarray()[0]

smishing_index = list(classifier.classes_).index("smishing")
spam_index = list(classifier.classes_).index("spam")

difference = active * (
    feature_log_probs[smishing_index] -
    feature_log_probs[spam_index]
)

top_smishing = np.argsort(difference)[::-1][:15]
top_spam = np.argsort(difference)[:15]

print("\n========== FEATURES FAVOURING SMISHING OVER SPAM ==========")

for index in top_smishing:
    if difference[index] > 0:
        print(feature_names[index], ":", round(difference[index], 4))

print("\n========== FEATURES FAVOURING SPAM OVER SMISHING ==========")

for index in top_spam:
    if difference[index] < 0:
        print(feature_names[index], ":", round(difference[index], 4))

# Find similar training examples
train_matrix = vectorizer.transform(X_train)
similarities = cosine_similarity(X, train_matrix)[0]

top_matches = np.argsort(similarities)[::-1][:5]

print("\n========== MOST SIMILAR TRAINING MESSAGES ==========")

for rank, index in enumerate(top_matches, 1):
    print(f"\n{rank}. Similarity: {similarities[index]:.4f}")
    print("Original label:", y_train[index])
    print("Message:", X_train[index])

print("\n========== DIAGNOSIS COMPLETE ==========")
