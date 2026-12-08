
import csv
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support
)

DATASET_PATH = "datasets/sms/Dataset_5971.csv"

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

print("Total messages:", len(messages))

# Keep final test set untouched
X_train, X_test, y_train, y_test = train_test_split(
    messages,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

print("Training messages:", len(X_train))
print("Untouched test messages:", len(X_test))

# Cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


def create_model(feature_type):
    if feature_type == "word":
        features = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=10000,
            sublinear_tf=True
        )

    else:
        features = FeatureUnion([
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

    return Pipeline([
        ("tfidf", features),
        ("classifier", MultinomialNB(alpha=0.1))
    ])


# Experiments
experiments = [
    {
        "name": "Baseline Word TF-IDF",
        "features": "word",
        "spam_weight": 1.0
    },
    {
        "name": "Word TF-IDF + Spam Weight 1.5",
        "features": "word",
        "spam_weight": 1.5
    },
    {
        "name": "Word TF-IDF + Spam Weight 2.0",
        "features": "word",
        "spam_weight": 2.0
    },
    {
        "name": "Combined Word + Character TF-IDF",
        "features": "combined",
        "spam_weight": 1.0
    }
]

print("\n========== SMS MODEL COMPARISON ==========")

all_results = []

for experiment in experiments:

    fold_results = []

    for train_indices, val_indices in cv.split(X_train, y_train):

        X_fold_train = [X_train[i] for i in train_indices]
        X_fold_val = [X_train[i] for i in val_indices]

        y_fold_train = [y_train[i] for i in train_indices]
        y_fold_val = [y_train[i] for i in val_indices]

        model = create_model(experiment["features"])

        # Give Spam messages additional training importance
        sample_weights = np.array([
            experiment["spam_weight"] if label == "spam" else 1.0
            for label in y_fold_train
        ])

        model.fit(
            X_fold_train,
            y_fold_train,
            classifier__sample_weight=sample_weights
        )

        predictions = model.predict(X_fold_val)

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_fold_val,
            predictions,
            labels=["legitimate", "spam", "smishing"],
            zero_division=0
        )

        fold_results.append({
            "accuracy": accuracy_score(y_fold_val, predictions) * 100,
            "macro_f1": f1_score(
                y_fold_val, predictions, average="macro"
            ),
            "spam_precision": precision[1],
            "spam_recall": recall[1],
            "spam_f1": f1[1],
            "legitimate_recall": recall[0]
        })

    result = {
        "name": experiment["name"]
    }

    for metric in fold_results[0]:
        if metric == "name":
            continue

        result[metric] = np.mean([
            fold[metric] for fold in fold_results
        ])

    all_results.append(result)

    print("\n----------------------------------------")
    print("Experiment:", experiment["name"])
    print(f"Accuracy: {result['accuracy']:.2f}%")
    print(f"Macro F1: {result['macro_f1']:.4f}")
    print(f"Spam Precision: {result['spam_precision']:.4f}")
    print(f"Spam Recall: {result['spam_recall']:.4f}")
    print(f"Spam F1: {result['spam_f1']:.4f}")
    print(f"Legitimate Recall: {result['legitimate_recall']:.4f}")

print("\n========== COMPARISON COMPLETE ==========")
print("Existing saved model was NOT modified.")
print("Final test set was NOT used.")
