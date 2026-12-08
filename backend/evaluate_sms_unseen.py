
import csv
import joblib
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load the trained SMS model
model = joblib.load("models/sms_naive_bayes.pkl")

messages = []
actual_labels = []

# Read unseen test dataset
with open("datasets/sms/sms_unseen_test.csv",
          "r", encoding="utf-8-sig", newline="") as file:

    reader = csv.DictReader(file)

    for row in reader:
        messages.append(row["TEXT"])
        actual_labels.append(row["LABEL"].strip().lower())

# Predict using ML model only
predictions = model.predict(messages)

print("\n========== UNSEEN SMS EVALUATION ==========\n")

correct = 0

for i, (message, actual, predicted) in enumerate(
        zip(messages, actual_labels, predictions), start=1):

    result = "PASS" if actual == predicted else "FAIL"

    if result == "PASS":
        correct += 1

    print(f"Test {i}: {result}")
    print("Message:", message)
    print("Actual:", actual.upper())
    print("Predicted:", predicted.upper())
    print("-" * 50)

# Overall accuracy
accuracy = accuracy_score(actual_labels, predictions)

print("\n========== PERFORMANCE ==========")
print("Total messages:", len(messages))
print("Correct predictions:", correct)
print("Incorrect predictions:", len(messages) - correct)
print(f"Accuracy: {accuracy * 100:.2f}%")

# Detailed metrics
print("\n========== CLASSIFICATION REPORT ==========")

print(classification_report(
    actual_labels,
    predictions,
    labels=["legitimate", "smishing", "spam"],
    zero_division=0
))

# Confusion matrix
print("\n========== CONFUSION MATRIX ==========")

print("Class order: legitimate, smishing, spam")

print(confusion_matrix(
    actual_labels,
    predictions,
    labels=["legitimate", "smishing", "spam"]
))
