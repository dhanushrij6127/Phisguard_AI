
import joblib

model = joblib.load(
    "models/sms_naive_bayes_word_only_backup.pkl"
)

messages = [
    "Your order has been shipped and will arrive tomorrow.",

    "Get 50% discount on all products. Visit our store today."
]

for message in messages:

    prediction = model.predict([message])[0]
    probabilities = model.predict_proba([message])[0]

    scores = dict(
        zip(model.classes_, probabilities * 100)
    )

    print("\n===================================")
    print("MESSAGE:", message)
    print("PREDICTION:", prediction.upper())

    print("\nCLASS PROBABILITIES:")

    for label, score in sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    ):
        print(f"{label.upper()}: {score:.2f}%")

    print("===================================")
