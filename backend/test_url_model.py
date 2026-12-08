
import joblib
import pandas as pd
import re
import string
import ipaddress
from urllib.parse import urlparse

# Feature extraction function
def extract_url_features(url):

    url = str(url).strip()

    parsed = urlparse(
        url if "://" in url else "http://" + url
    )

    domain = parsed.hostname or ""
    parts = domain.split(".") if domain else []

    try:
        ipaddress.ip_address(domain)
        is_ip = 1
    except ValueError:
        is_ip = 0

    url_length = len(url)
    letters = sum(c.isalpha() for c in url)
    digits = sum(c.isdigit() for c in url)
    special_chars = sum(c in string.punctuation for c in url)

    encoded = re.findall(r"%[0-9a-fA-F]{2}", url)
    obfuscated_count = len(encoded)

    return {
        "URLLength": url_length,
        "DomainLength": len(domain),
        "IsDomainIP": is_ip,
        "TLDLength": len(parts[-1]) if parts else 0,
        "NoOfSubDomain": max(0, len(parts) - 2),
        "HasObfuscation": int(obfuscated_count > 0 or "@" in url),
        "NoOfObfuscatedChar": obfuscated_count,
        "ObfuscationRatio": obfuscated_count / max(url_length, 1),
        "NoOfLettersInURL": letters,
        "LetterRatioInURL": letters / max(url_length, 1),
        "NoOfDegitsInURL": digits,
        "DegitRatioInURL": digits / max(url_length, 1),
        "NoOfEqualsInURL": url.count("="),
        "NoOfQMarkInURL": url.count("?"),
        "NoOfAmpersandInURL": url.count("&"),
        "NoOfOtherSpecialCharsInURL": special_chars,
        "SpacialCharRatioInURL": special_chars / max(url_length, 1),
        "IsHTTPS": int(parsed.scheme.lower() == "https")
    }


# Load trained model
saved_data = joblib.load("models/url_random_forest.pkl")

model = saved_data["model"]
features = saved_data["features"]

# Get URL from user
url = input("Enter a URL to check: ")

# Extract features
url_features = extract_url_features(url)

input_data = pd.DataFrame([url_features])[features]


# Predict
prediction = model.predict(input_data)[0]
probabilities = model.predict_proba(input_data)[0]

# Get phishing probability using the model's class labels
phishing_index = list(model.classes_).index(0)
phishing_probability = probabilities[phishing_index]

# Calculate risk score (0 to 100)
risk_score = round(phishing_probability * 100, 2)

# Determine risk level
if risk_score < 30:
    risk_level = "LOW"
elif risk_score < 70:
    risk_level = "MEDIUM"
else:
    risk_level = "HIGH"

# Identify suspicious URL indicators
reasons = []

if url_features["IsHTTPS"] == 0:
    reasons.append("Website does not use HTTPS")

if url_features["IsDomainIP"] == 1:
    reasons.append("URL uses an IP address instead of a domain")

if "@" in url:
    reasons.append("URL contains the @ symbol")

if url_features["HasObfuscation"] == 1:
    reasons.append("URL contains encoded or obfuscated characters")

if url_features["NoOfSubDomain"] >= 3:
    reasons.append("URL contains multiple subdomains")

if url_features["URLLength"] > 75:
    reasons.append("URL is unusually long")

if url_features["NoOfDegitsInURL"] >= 10:
    reasons.append("URL contains many numerical characters")

# Display results
print("\n========== PHISHGUARD AI ==========")

print("\nPrediction:")
print("PHISHING" if prediction == 0 else "LEGITIMATE")

print("\nRisk Score:", risk_score, "/ 100")
print("Risk Level:", risk_level)

# Visual risk bar
filled = int(risk_score // 5)
bar = "█" * filled + "░" * (20 - filled)

print("\nRisk Indicator:")
print(f"[{bar}] {risk_score}%")

print("\nSuspicious Indicators:")

if reasons:
    for reason in reasons:
        print("-", reason)
else:
    print("No suspicious URL patterns detected.")

    
# Random Forest Feature Importance
print("\n----- TOP 5 MODEL FEATURES -----")

importance = model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance.head(5).to_string(index=False))



# Detailed URL Feature Analysis
print("\n----- URL FEATURE ANALYSIS -----")


feature_labels = {
    "URLLength": "URL Length",
    "DomainLength": "Domain Length",
    "IsDomainIP": "Uses IP Address",
    "TLDLength": "TLD Length",
    "NoOfSubDomain": "Number of Subdomains",
    "HasObfuscation": "Obfuscation Detected",
    "NoOfObfuscatedChar": "Encoded Characters",
    "ObfuscationRatio": "Obfuscation Ratio",
    "NoOfLettersInURL": "Number of Letters",
    "LetterRatioInURL": "Letter Ratio",
    "NoOfDegitsInURL": "Number of Digits",
    "DegitRatioInURL": "Digit Ratio",
    "NoOfEqualsInURL": "Equals Symbols",
    "NoOfQMarkInURL": "Question Marks",
    "NoOfAmpersandInURL": "Ampersands",
    "NoOfOtherSpecialCharsInURL": "Special Characters",
    "SpacialCharRatioInURL": "Special Character Ratio",
    "IsHTTPS": "HTTPS Enabled"
}


for feature, label in feature_labels.items():
    print(f"{label}: {url_features[feature]}")


print("\n===================================")
