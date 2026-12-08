
import joblib
import numpy as np

from url_features import extract_url_features, normalize_url

saved_data = joblib.load("models/url_random_forest.pkl")

model = saved_data["model"]
feature_names = saved_data["features"]

test_urls = [
    "https://www.meesho.com",
    "https://www.meesho.com/",
    "https://meesho.com",
    "https://meesho.com/",
    "https://www.google.com",
    "https://www.amazon.in",
    "https://www.flipkart.com",
    "http://paypal-login-security-example.com"
]

print("\n========== UPDATED MODEL TEST ==========")

for url in test_urls:

    normalized = normalize_url(url)

    extracted = extract_url_features(url)

    input_data = np.array(
        [[extracted[name] for name in feature_names]],
        dtype=float
    )

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    phishing_index = list(model.classes_).index(0)
    legitimate_index = list(model.classes_).index(1)

    phishing_probability = probabilities[phishing_index] * 100
    legitimate_probability = probabilities[legitimate_index] * 100

    print("\n" + "-" * 45)
    print("Original URL:", url)
    print("Normalized URL:", normalized)
    print("Prediction:", "PHISHING" if prediction == 0 else "LEGITIMATE")
    print(f"Phishing probability: {phishing_probability:.2f}%")
    print(f"Legitimate probability: {legitimate_probability:.2f}%")

print("\n========== TEST COMPLETED ==========")
