
import csv

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

DATASET_PATH = "datasets/sms/sms_cleaned.csv"

messages = []
labels = []

with open(DATASET_PATH, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        messages.append(row["TEXT"])
        labels.append(row["LABEL"])

X_train, X_test, y_train, y_test = train_test_split(
    messages,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

model = Pipeline([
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

print("Training combined model on cleaned dataset...")
model.fit(X_train, y_train)

tests = [
    ("Normal delivery",
     "Your order has been shipped and will arrive tomorrow.",
     "legitimate"),

    ("Bank phishing",
     "URGENT! Your bank account is blocked. Verify your PIN immediately.",
     "smishing"),

    ("Promotional discount",
     "Get 50% discount on all products. Visit our store today.",
     "spam"),

    ("Prize scam",
     "Congratulations! You won a prize. Click this link to claim your reward.",
     "smishing"),

    ("Normal conversation",
     "Hey, are we meeting at college tomorrow?",
     "legitimate"),

    ("Unwanted advertisement",
     "Subscribe now to receive special offers and promotional updates.",
     "spam"),

    ("Fake account alert",
     "Your account will be suspended today. Click this link to verify your details.",
     "smishing"),

    ("Normal payment update",
     "Your payment was successful. Thank you for shopping with us.",
     "legitimate"),

    ("Fake lottery",
     "You have won a lottery worth 10 lakh. Send your bank details to claim.",
     "smishing"),

    ("Ordinary reminder",
     "Reminder: Your appointment is scheduled for tomorrow at 10 AM.",
     "legitimate")
]

correct = 0

print("\n========== CLEAN COMBINED MODEL TEST ==========")

for name, message, expected in tests:
    prediction = model.predict([message])[0]
    probabilities = model.predict_proba([message])[0]

    scores = dict(zip(model.classes_, probabilities * 100))

    passed = prediction == expected
    correct += int(passed)

    print("\nTest:", name)
    print("Expected:", expected.upper())
    print("Predicted:", prediction.upper())
    print("Result:", "PASS" if passed else "CHECK")

    print(
        "Scores:",
        " | ".join(
            f"{label}: {score:.2f}%"
            for label, score in scores.items()
        )
    )

print("\n==============================================")
print("Correct:", correct, "/", len(tests))
print("Manual test score:", round(correct / len(tests) * 100, 2), "%")
