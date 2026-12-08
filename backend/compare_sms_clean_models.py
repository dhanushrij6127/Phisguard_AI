
import csv

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

DATASET_PATH = "datasets/sms/sms_cleaned.csv"

messages = []
labels = []

# Load cleaned dataset
with open(DATASET_PATH, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        messages.append(row["TEXT"])
        labels.append(row["LABEL"])

# Create one common split for both models
X_train, X_test, y_train, y_test = train_test_split(
    messages,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

models = {
    "WORD TF-IDF": Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=10000,
            sublinear_tf=True
        )),
        ("classifier", MultinomialNB(alpha=0.1))
    ]),

    "WORD + CHARACTER TF-IDF": Pipeline([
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
}

for name, model in models.items():

    print("\n========================================")
    print(name)
    print("========================================")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print(
        "\nAccuracy:",
        round(accuracy_score(y_test, predictions) * 100, 2),
        "%"
    )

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

print("\n========== COMPARISON COMPLETE ==========")
