
import csv

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

messages = []
labels = []

def normalize_label(label):
    label = label.strip().lower()

    label_mapping = {
        "ham": "legitimate",
        "legitimate": "legitimate",
        "smishing": "smishing",
        "spam": "spam"
    }

    return label_mapping[label]

# Load cleaned dataset
with open("datasets/sms/sms_cleaned.csv", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        messages.append(row["TEXT"])
        labels.append(normalize_label(row["LABEL"]))

# Load supplementary examples
with open("datasets/sms/sms_extra.csv", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        messages.append(row["TEXT"])
        labels.append(normalize_label(row["LABEL"]))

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

model.fit(messages, labels)

tests = [
    ("legitimate", "Your electricity bill has been paid. Receipt is available in the app."),
    ("legitimate", "Rs 850 was credited to your savings account today."),
    ("legitimate", "Your UPI transfer to the merchant is complete."),
    ("legitimate", "Your order has been dispatched. Thank you for your purchase."),
    ("smishing", "Your debit card is blocked. Reply with your OTP to reactivate it."),
    ("smishing", "Your bank account will close tonight. Open this link to confirm your identity."),
    ("smishing", "A suspicious login was detected. Enter your password at this link immediately."),
    ("smishing", "You are eligible for a tax refund. Submit your card details to receive it."),
    ("spam", "Weekend sale! Buy two products and get one free."),
    ("spam", "Join our premium membership today and enjoy exclusive shopping deals."),
    ("legitimate", "Your appointment is confirmed for Monday at 11 AM."),
    ("smishing", "Your parcel is on hold. Pay a small fee through this link to release it.")
]

correct = 0

print("\n========== UNSEEN MESSAGE TEST ==========")

for expected, message in tests:
    predicted = model.predict([message])[0]
    probabilities = model.predict_proba([message])[0]

    scores = dict(zip(model.classes_, probabilities))

    passed = predicted == expected
    correct += int(passed)

    print("\nMessage:", message)
    print("Expected:", expected.upper())
    print("Predicted:", predicted.upper())
    print("Scores:")

    for label, score in sorted(scores.items()):
        print(f"  {label.upper()}: {score * 100:.2f}%")

    print("Result:", "PASS" if passed else "CHECK")

print("\nCorrect:", correct, "/", len(tests))
print("Test score:", round(correct / len(tests) * 100, 2), "%")
