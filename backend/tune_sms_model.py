
import csv

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score, classification_report

messages = []
labels = []

with open("datasets/sms/Dataset_5971.csv",
          encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        message = row["TEXT"].strip()
        label = row["LABEL"].strip().lower()

        if not message:
            continue

        if label == "ham":
            label = "legitimate"
        elif label not in ["spam", "smishing"]:
            continue

        messages.append(message)
        labels.append(label)

X_train, X_test, y_train, y_test = train_test_split(
    messages,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

for alpha in [0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]:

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

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    report = classification_report(
        y_test,
        predictions,
        labels=["legitimate", "spam", "smishing"],
        output_dict=True,
        zero_division=0
    )

    print("\nAlpha:", alpha)
    print("Accuracy:", round(accuracy_score(y_test, predictions) * 100, 2))
    print("Macro F1:", round(f1_score(y_test, predictions, average="macro"), 4))
    print("Spam Recall:", round(report["spam"]["recall"], 4))
    print("Spam Precision:", round(report["spam"]["precision"], 4))
    print("Smishing Recall:", round(report["smishing"]["recall"], 4))
