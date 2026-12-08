from flask import Flask, request, jsonify
from flask_cors import CORS

import joblib
import numpy as np
import re
import ipaddress

from urllib.parse import urlsplit

from backend.url_features import extract_url_features, normalize_url


app = Flask(__name__)
CORS(app)


# ==========================================
# LOAD TRAINED ML MODELS
# ==========================================

# URL Random Forest model
saved_data = joblib.load("models/url_random_forest.pkl")

url_model = saved_data["model"]
url_features = saved_data["features"]

# SMS Calibrated Linear SVM model
sms_model = joblib.load(
    "models/sms_linear_svc_calibrated_candidate.pkl"
)



# ==========================================
# URL VALIDATION
# ==========================================

def validate_url(url):

    url = url.strip()

    if not url:
        return False, "Please enter a URL"

    if any(char.isspace() or ord(char) < 32 for char in url):
        return False, "Invalid URL: spaces are not allowed"

    if "://" not in url:
        url = "https://" + url

    try:
        parsed = urlsplit(url)

        if parsed.scheme.lower() not in ("http", "https"):
            return False, "Only HTTP and HTTPS URLs are supported"

        hostname = parsed.hostname

        if not hostname:
            return False, "Invalid URL: hostname is missing"

        try:
            parsed.port
        except ValueError:
            return False, "Invalid URL: port number is invalid"

        hostname = hostname.rstrip(".").lower()

        if not hostname:
            return False, "Invalid URL: hostname is missing"

        try:
            ipaddress.ip_address(hostname)
            return True, ""
        except ValueError:
            pass

        try:
            hostname = hostname.encode("idna").decode("ascii")
        except UnicodeError:
            return False, "Invalid URL: hostname is not valid"

        if hostname == "localhost":
            return True, ""

        if "." not in hostname:
            return False, "Invalid URL: enter a valid domain name"

        if len(hostname) > 253:
            return False, "Invalid URL: domain name is too long"

        labels = hostname.split(".")

        for label in labels:

            if (
                not label
                or len(label) > 63
                or not re.fullmatch(
                    r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?",
                    label
                )
            ):
                return False, "Invalid URL: domain name format is incorrect"

        return True, ""

    except ValueError:
        return False, "Invalid URL format"


# ==========================================
# EXPLAIN URL INDICATORS
# ==========================================

def explain_url(url):

    normalized_url = normalize_url(url)
    parsed = urlsplit(normalized_url)
    domain = (parsed.hostname or "").lower()

    reasons = []

    if parsed.scheme.lower() == "http":
        reasons.append("URL uses HTTP instead of HTTPS")

    if domain.count("-") >= 2:
        reasons.append("Domain contains multiple hyphens")

    if len(domain) > 30:
        reasons.append("Unusually long domain name")

    if re.search(r"\d", domain):
        reasons.append("Domain contains numeric characters")

    if "@" in url:
        reasons.append("URL contains an @ symbol")

    if not reasons:
        reasons.append(
            "No suspicious indicators found by the basic URL checks"
        )

    return reasons


# ==========================================
# URL SCANNING API
# ==========================================

@app.route("/api/scan-url", methods=["POST"])
def scan_url():

    data = request.get_json(silent=True) or {}

    url = str(data.get("url", "")).strip()

    if url and "://" not in url:
        url = "https://" + url

    is_valid, error_message = validate_url(url)

    if not is_valid:
        return jsonify({"error": error_message}), 400

    try:

        normalized_url = normalize_url(url)

        extracted_features = extract_url_features(url)

        input_data = np.array(
            [[extracted_features[feature] for feature in url_features]],
            dtype=float
        )

        prediction = int(url_model.predict(input_data)[0])

        probabilities = url_model.predict_proba(input_data)[0]

        class_probabilities = {
            int(label): float(probability)
            for label, probability in zip(
                url_model.classes_,
                probabilities
            )
        }

        phishing_probability = (
            class_probabilities.get(0, 0.0) * 100
        )

        legitimate_probability = (
            class_probabilities.get(1, 0.0) * 100
        )

        result = (
            "PHISHING" if prediction == 0 else "LEGITIMATE"
        )

        reasons = explain_url(url)

        return jsonify({

            "url": url,
            "normalized_url": normalized_url,
            "prediction": result,

            "phishing_probability": round(
                phishing_probability, 2
            ),

            "legitimate_probability": round(
                legitimate_probability, 2
            ),

            "reasons": reasons

        })

    except Exception:
        app.logger.exception("URL scanning failed")

        return jsonify({
            "error": "Unable to scan this URL. Please try again."
        }), 500


# ==========================================
# EXPLAIN SMS INDICATORS
# ==========================================

def explain_sms(message):

    text = message.lower()
    reasons = []

    # Urgency indicators
    urgency_pattern = (
        r"\b(urgent|immediately|act now|tonight|"
        r"expires today|within 24 hours|right away)\b"
    )

    if re.search(urgency_pattern, text):
        reasons.append("Message contains urgency-related language")

    # Identity and credential indicators
    credential_pattern = (
        r"\b(verify your account|confirm your identity|"
        r"identity verification|password|otp|pin|"
        r"account verification|card details)\b"
    )

    if re.search(credential_pattern, text):
        reasons.append(
            "Message requests or refers to credentials or identity verification"
        )

    # Account threat indicators
    account_threat_pattern = (
        r"\b(account.{0,35}(close|closed|suspend|suspended|"
        r"block|blocked|deactivate|deactivated)|"
        r"permanent closure)\b"
    )

    account_threat = bool(re.search(account_threat_pattern, text))

    if account_threat:
        reasons.append(
            "Message contains a possible account suspension or closure threat"
        )

    # Delivery and parcel indicators
    delivery_pattern = r"\b(parcel|package|delivery|customs)\b"

    payment_pattern = (
        r"\b(pay|payment|fee|charge|charges|"
        r"release|customs fee|delivery fee)\b"
    )

    delivery_related = bool(re.search(delivery_pattern, text))

    delivery_payment = (
        delivery_related and bool(re.search(payment_pattern, text))
    )

    if delivery_payment:
        reasons.append(
            "Message contains a possible parcel or delivery payment request"
        )

    # Financial indicators
    financial_pattern = (
        r"\b(bank account|credit card|debit card|"
        r"transaction|refund|payment|prize money)\b"
    )

    if re.search(financial_pattern, text):
        reasons.append("Message contains financial-related terms")

    # URL indicators
    has_url = bool(re.search(
        r"https?://\S+|www\.\S+",
        message,
        re.IGNORECASE
    ))

    if has_url:
        reasons.append("Message contains a web link")

    # Link invitation
    link_invitation = bool(re.search(
        r"\b(click|open|visit|follow)\b.{0,35}\b(link|url)\b|"
        r"\bthrough this link\b",
        text
    ))

    # Promotional indicators
    promotional_pattern = (
        r"\b(free entry|claim your prize|winner|"
        r"congratulations|special offer|discount)\b"
    )

    if re.search(promotional_pattern, text):
        reasons.append(
            "Message contains promotional or prize-related language"
        )

    # Phone number indicator
    if re.search(r"\b(?:\+?\d[\d\s-]{7,}\d)\b", message):
        reasons.append("Message contains a phone-number-like sequence")

    if not reasons:
        reasons.append(
            "No suspicious indicators detected by the basic SMS checks"
        )

    return reasons


# ==========================================
# HYBRID SMS RISK ASSESSMENT
# ==========================================

def assess_sms(message, ml_prediction):

    text = message.lower()

       # Ignore explicit security warnings that tell users NOT to share credentials
    credential_text = re.sub(
        r"\b(?:do not|don't|never|should not|must not)\s+"
        r"(?:share|send|reveal|provide|disclose|reply with)\b"
        r".{0,50}\b(otp|one.time password|upi pin|pin|"
        r"password|cvv|card number|banking credentials)\b",
        "",
        text
    )

    # Detect actual requests to disclose sensitive credentials
    credential_request = bool(re.search(
        r"\b(share|send|reply with|provide|enter|"
        r"submit|reveal|tell us|confirm)\b"
        r".{0,50}\b(otp|one.time password|upi pin|pin|"
        r"password|cvv|card number|banking credentials)\b"
        r"|\b(otp|upi pin|cvv|password|card details)\b"
        r".{0,50}\b(required|needed|to receive|to claim|"
        r"to cancel|to verify|to reactivate)\b",
        credential_text
    ))

    # Strong account threat
    account_threat = bool(re.search(
        r"\b(account|card|sim|banking access).{0,45}"
        r"\b(close|closed|closure|suspend|suspended|"
        r"block|blocked|deactivate|deactivated|freeze|frozen)\b",
        text
    ))

    identity_request = bool(re.search(
    r"\b(verify your identity|verify identity|"
    r"verify your bank account|verify your account|"
    r"confirm your identity|confirm your account|"
    r"identity verification|account verification|"
    r"complete verification|"
    r"enter your otp|share your otp|password|"
    r"card details|banking credentials)\b",
    text
))

    urgency = bool(re.search(
        r"\b(urgent|immediately|act now|tonight|"
        r"expires today|within 24 hours|right away|"
        r"unless you|before your account)\b",
        text
    ))

    # Delivery-related payment scam
    delivery = bool(re.search(
        r"\b(parcel|package|delivery|customs)\b",
        text
    ))

    delivery_payment = bool(re.search(
        r"\b(pay|payment|fee|charge|charges|release|"
        r"customs fee|delivery fee)\b",
        text
    ))

    delivery_scam = (
        delivery
        and delivery_payment
        and bool(re.search(
            r"\b(on hold|failed|release|pending|"
            r"small fee|customs|unpaid|link|click)\b",
            text
        ))
    )

    # Link combined with credential request
    has_url = bool(re.search(
        r"https?://\S+|www\.\S+",
        text
    ))

    link_invitation = bool(re.search(
        r"\b(click|open|visit|follow)\b.{0,35}\b(link|url)\b|"
        r"\bthrough this link\b",
        text
    ))

    link_credential_scam = (
        (has_url or link_invitation)
        and (identity_request or credential_request)
    )

    # Strong smishing indicators

        # Detect suspicious utility disconnection payment requests
    utility_disconnection = bool(re.search(
        r"\b(electricity|electric|power|water|gas)\b"
        r".{0,60}\b(connection|service|supply)\b"
        r".{0,60}\b(disconnect|disconnected|disconnecting|"
        r"cut off|suspend|suspended)\b"
        r"|\b(disconnect|disconnected|disconnection)\b"
        r".{0,60}\b(electricity|electric|power|water|gas)\b",
        text
    ))

    utility_payment_request = bool(re.search(
        r"\b(pay|payment|clear|settle)\b"
        r".{0,50}\b(bill|dues|outstanding|amount|fee)\b"
        r"|\b(bill|dues|outstanding amount)\b"
        r".{0,50}\b(pay|payment|clear|settle)\b",
        text
    ))

    utility_link = has_url or link_invitation

    utility_smishing = (
        utility_disconnection
        and utility_payment_request
        and utility_link
    )

    strong_smishing = (
        credential_request
        or link_credential_scam
        or delivery_scam
        or utility_smishing
        or (
            account_threat
            and identity_request
            and (urgency or has_url or link_invitation)
        )
    )

    
    if strong_smishing:
        return "smishing", "ML + strong rule-based indicators"

    promotional_offer = bool(re.search(
        r"\b(offers?|discounts?|off|sale|deals?|"
        r"loyalty programme|shopping rewards?|"
        r"member discounts|collection)\b",
        text
    ))

    promotional_action = bool(re.search(
        r"\b(get|enjoy|join|discover|explore|"
        r"shop|save|earn|selected|now available)\b",
        text
    ))

    transactional_context = bool(re.search(
        r"\b(renewed|renewal|payment received|"
        r"was received|credited|transaction|"
        r"account balance|bank statement|"
        r"application is under review)\b",
        text
    ))

    if (
        promotional_offer
        and promotional_action
        and not transactional_context
    ):
        return "spam", "Contextual promotional indicators"

    return ml_prediction.lower(), "ML prediction"

# ==========================================
# SMS SCANNING API
# ==========================================

@app.route("/api/scan-sms", methods=["POST"])
def scan_sms():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "error": "Please send a valid JSON request"
        }), 400

    message = data.get("message", "")

    if not isinstance(message, str):
        return jsonify({
            "error": "Message must be text"
        }), 400

    message = message.strip()

    if not message:
        return jsonify({
            "error": "Please enter a message"
        }), 400

    if len(message) > 5000:
        return jsonify({
            "error": "Message is too long. Maximum length is 5000 characters."
        }), 400

    try:

        # 1. Original ML prediction
        ml_prediction = str(
            sms_model.predict([message])[0]
        ).lower()
       
        probabilities = sms_model.predict_proba([message])[0]

        class_probabilities = {
            str(label).lower(): float(probability) * 100
            for label, probability in zip(
                sms_model.classes_,
                probabilities
            )
        }

        formatted_probabilities = {
            label: round(
                class_probabilities.get(label, 0.0), 2
            )
            for label in ["legitimate", "spam", "smishing"]
        }

        # 2. Hybrid final assessment
        final_prediction, assessment_source = assess_sms(
            message,
            ml_prediction
        )

        # 3. Generate explanations
        reasons = explain_sms(message)

        # Add model classification context when no specific indicators exist
        if (
            len(reasons) == 1
            and reasons[0] == (
                "No suspicious indicators detected by the basic SMS checks"
            )
        ):

            if final_prediction == "spam":
                reasons = [
                    "The ML model classified this message as unsolicited or promotional spam"
                ]

            elif final_prediction == "smishing":
                reasons = [
                    "The ML model identified patterns associated with phishing or smishing"
                ]

            else:
                reasons = [
                    "No suspicious indicators detected; the ML model classified this message as legitimate"
                ]

        # 4. Final risk category
        risk_levels = {
            "legitimate": "LOW",
            "spam": "MEDIUM",
            "smishing": "HIGH"
        }

        final_risk = risk_levels.get(
            final_prediction,
            "UNKNOWN"
        )

        ml_risk = risk_levels.get(
            ml_prediction,
            "UNKNOWN"
        )

        # 5. Return API response
        return jsonify({

            "message": message,

            # Original ML output
           "prediction": final_prediction.upper(),
            "ml_prediction": ml_prediction.upper(),
            "ml_risk_level": ml_risk,

            # Final hybrid output
            "final_prediction": final_prediction.upper(),
            "risk_level": final_risk,
            "assessment_source": assessment_source,

            # ML model scores
            "probabilities": formatted_probabilities,

            # Explanation indicators
            "reasons": reasons

        })

    except Exception:
        app.logger.exception("SMS scanning failed")

        return jsonify({
            "error": "Unable to scan this message. Please try again."
        }), 500


# ==========================================
# START FLASK SERVER
# ==========================================

if __name__ == "__main__":

    app.run(
        debug=True,
        port=5000
    )
