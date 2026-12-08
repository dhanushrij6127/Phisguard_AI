
import csv
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

DATASET_PATH = "datasets/sms/Dataset_5971.csv"
MODEL_PATH = "models/sms_naive_bayes.pkl"

messages = []
labels = []

# Load dataset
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

# Recreate the original train/test split
X_train, X_test, y_train, y_test = train_test_split(
    messages,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

# Load existing model
baseline_model = joblib.load(MODEL_PATH)

# Build the combined Word + Character model
combined_features = FeatureUnion([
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

combined_model = Pipeline([
    ("tfidf", combined_features),
    ("classifier", MultinomialNB(alpha=0.1))
])

# Train candidate only on training data
combined_model.fit(X_train, y_train)

# Evaluate both models on the same untouched test data
models = [
    ("Existing Word TF-IDF Model", baseline_model),
    ("Combined Word + Character Model", combined_model)
]

for model_name, model in models:

    predictions = model.predict(X_test)

    print("\n========================================")
    print(model_name)
    print("========================================")

    print(f"Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        labels=["legitimate", "spam", "smishing"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=["legitimate", "spam", "smishing"]
    ))

print("\nFinal evaluation completed.")
print("No saved model was overwritten.")
