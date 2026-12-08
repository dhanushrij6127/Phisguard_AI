
import csv

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score

CLEAN_PATH = "datasets/sms/sms_cleaned.csv"
EXTRA_PATH = "datasets/sms/sms_extra.csv"

messages = []
labels = []

# Load cleaned original dataset
with open(CLEAN_PATH, "r", encoding="utf-8-sig", newline="") as file:
    for row in csv.DictReader(file):
        messages.append(row["TEXT"])
        labels.append(row["LABEL"])

# Load supplementary examples
extra_messages = []
extra_labels = []

with open(EXTRA_PATH, "r", encoding="utf-8-sig", newline="") as file:
    for row in csv.DictReader(file):
        extra_messages.append(row["TEXT"])
        extra_labels.append(row["LABEL"])

print("Original records:", len(messages))
print("Supplementary records:", len(extra_messages))

# Keep the original test set untouched by supplementary examples.
X_train, X_test, y_train, y_test = train_test_split(
    messages,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

def create_model():
    return Pipeline([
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

# Experiment 1: Original cleaned dataset
model_original = create_model()
model_original.fit(X_train, y_train)

# Experiment 2: Add supplementary examples only to training data
X_augmented = X_train + extra_messages
y_augmented = y_train + extra_labels

model_augmented = create_model()
model_augmented.fit(X_augmented, y_augmented)

tests = [
    ("Normal payment confirmation",
     "Your payment was successful. Thank you for shopping with us.",
     "legitimate"),

    ("Normal bank transaction",
     "Your bank transaction has been completed successfully.",
     "legitimate"),

    ("Normal wallet recharge",
     "Your wallet recharge was successful. Thank you.",
     "legitimate"),

    ("Bank phishing",
     "URGENT! Your bank account is blocked. Verify your details immediately.",
     "smishing"),

    ("Fake KYC",
     "Your Paytm KYC has expired. Click this link to update your details.",
     "smishing"),

    ("Fake refund",
     "Your refund is pending. Click this link and enter your bank details.",
     "smishing"),

    ("Promotional advertisement",
     "Get 50% discount on all products. Visit our store today.",
     "spam")
]

print("\n========== MODEL COMPARISON ==========")

for name, message, expected in tests:
    original_prediction = model_original.predict([message])[0]
    augmented_prediction = model_augmented.predict([message])[0]
    original_scores = dict(zip(
    model_original.classes_,
    model_original.predict_proba([message])[0] * 100
))

    augmented_scores = dict(zip(
    model_augmented.classes_,
    model_augmented.predict_proba([message])[0] * 100
))

    print("\nTest:", name)
    print("Expected:", expected.upper())
    print("Original:", original_prediction.upper())
    print("Augmented:", augmented_prediction.upper())
    

    print(
        "Original:",
        "PASS" if original_prediction == expected else "CHECK"
    )

    print(
        "Augmented:",
        "PASS" if augmented_prediction == expected else "CHECK"
    )
    print("Original scores:", {
        str(k): round(float(v), 2)
        for k, v in original_scores.items()
    })

    print("Augmented scores:", {
        str(k): round(float(v), 2)
        for k, v in augmented_scores.items()
    })

print("\n========== HELD-OUT DATASET PERFORMANCE ==========")

for name, model in [
    ("Original model", model_original),
    ("Augmented model", model_augmented)
]:
    predictions = model.predict(X_test)

    print("\n", name)
    print("Accuracy:", round(
        accuracy_score(y_test, predictions) * 100, 2
    ), "%")
    print("Macro F1:", round(
        f1_score(y_test, predictions, average="macro"), 4
    ))

print("\n========== EXPERIMENT COMPLETE ==========")
