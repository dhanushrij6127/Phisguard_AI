
import csv

from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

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

vectorizer = FeatureUnion([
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

print("Preparing training messages...")
X_train_vectors = vectorizer.fit_transform(X_train)

test_message = (
    "Your payment was successful. "
    "Thank you for shopping with us."
)

query_vector = vectorizer.transform([test_message])

similarities = cosine_similarity(
    query_vector,
    X_train_vectors
).flatten()

top_indices = similarities.argsort()[-5:][::-1]

print("\n========== SIMILAR TRAINING MESSAGES ==========")
print("Test message:", test_message)

for rank, index in enumerate(top_indices, start=1):
    print(f"\nRank: {rank}")
    print("Label:", y_train[index].upper())
    print("Similarity:", round(similarities[index] * 100, 2), "%")
    print("Message:", X_train[index])

print("\n========== DIAGNOSIS COMPLETE ==========")
