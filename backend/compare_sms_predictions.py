
import joblib

messages = [
    "Congratulations! You are selected for a special offer. Get 70% discount on all products today. Shop now and enjoy this limited-time deal!",

    "URGENT! Your bank account will be blocked today. Verify your account immediately by clicking this link http://example.com",

    "Your order has been shipped and will be delivered tomorrow. Track your order using the official shopping app.",

    "Congratulations! You won a prize. Click this link immediately to claim your reward.",

    "Get 50% discount on our products. Visit our store today."
]

models = {
    "WORD ONLY": "models/sms_naive_bayes_word_only_backup.pkl",
    "WORD + CHARACTER": "models/sms_naive_bayes.pkl"
}

for model_name, model_path in models.items():
    model = joblib.load(model_path)

    print("\n====================================")
    print(model_name)
    print("====================================")

    for message in messages:
        prediction = model.predict([message])[0]
        probabilities = model.predict_proba([message])[0]

        scores = dict(zip(model.classes_, probabilities * 100))

        print("\nMessage:", message)
        print("Prediction:", prediction.upper())
        print(
            "Legitimate: {:.2f}% | Spam: {:.2f}% | Smishing: {:.2f}%".format(
                scores["legitimate"],
                scores["spam"],
                scores["smishing"]
            )
        )
