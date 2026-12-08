
import csv
import os

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Dataset path
DATASET_PATH = "datasets/sms/Dataset_5971.csv"

messages = []
labels = []

# Load and normalize dataset
with open(DATASET_PATH, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        message = row["TEXT"].strip()
        label = row["LABEL"].strip().lower()

        if not message:
            continue

        if label == "ham":
            labels.append("legitimate")
        elif label == "spam":
            labels.append("spam")
        elif label == "smishing":
            labels.append("smishing")
        else:
            continue

        messages.append(message)

print("Total messages:", len(messages))

# Keep a final test set untouched
X_train, X_test, y_train, y_test = train_test_split(
    messages,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

print("Training messages:", len(X_train))
print("Final test messages:", len(X_test))

# Five-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

alpha_values = [0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]

scoring = {
    "accuracy": "accuracy",
    "macro_f1": "f1_macro"
}

print("\n========== SMS CROSS-VALIDATION RESULTS ==========")

for alpha in alpha_values:

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=10000,
            sublinear_tf=True
        )),
        ("classifier", MultinomialNB(alpha=alpha))
    ])

    results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    accuracy = results["test_accuracy"].mean() * 100
    macro_f1 = results["test_macro_f1"].mean()

    print(f"\nAlpha: {alpha}")
    print(f"Mean Accuracy: {accuracy:.2f}%")
    print(f"Mean Macro F1: {macro_f1:.4f}")

print("\nCross-validation completed.")
print("Existing saved model was NOT modified.")
