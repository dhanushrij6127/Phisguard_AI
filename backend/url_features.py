
import re
import string
import ipaddress

from urllib.parse import urlsplit, unquote


SUSPICIOUS_WORDS = {
    "login", "signin", "verify", "verification", "secure",
    "account", "update", "password", "credential", "banking",
    "wallet", "payment", "confirm", "suspend", "unlock",
    "authenticate", "recovery"
}


def normalize_url(url):
    url = str(url).strip()

    if not url:
        return "http://"

    if "://" not in url:
        url = "http://" + url

    parsed = urlsplit(url)

    netloc = parsed.netloc

    if netloc.lower().startswith("www."):
        netloc = netloc[4:]

    path = "" if parsed.path == "/" else parsed.path

    return urlsplit(
        urlunsplit_safe(parsed.scheme, netloc, path,
                        parsed.query, parsed.fragment)
    ).geturl()


def urlunsplit_safe(scheme, netloc, path, query, fragment):
    from urllib.parse import urlunsplit
    return urlunsplit((scheme, netloc, path, query, fragment))


def extract_url_features(url):

    url = normalize_url(url)
    parsed = urlsplit(url)

    domain = parsed.hostname or ""
    path = parsed.path or ""
    query = parsed.query or ""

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

    decoded_url = unquote(url).lower()

    suspicious_word_count = sum(
        len(re.findall(r"\b" + re.escape(word) + r"\b", decoded_url))
        for word in SUSPICIOUS_WORDS
    )

    return {
        # Original 18 features
        "URLLength": url_length,
        "DomainLength": len(domain),
        "IsDomainIP": is_ip,
        "TLDLength": len(parts[-1]) if parts else 0,
        "NoOfSubDomain": max(0, len(parts) - 2),
        "HasObfuscation": int(bool(encoded) or "@" in url),
        "NoOfObfuscatedChar": len(encoded),
        "ObfuscationRatio": len(encoded) / max(url_length, 1),
        "NoOfLettersInURL": letters,
        "LetterRatioInURL": letters / max(url_length, 1),
        "NoOfDegitsInURL": digits,
        "DegitRatioInURL": digits / max(url_length, 1),
        "NoOfEqualsInURL": url.count("="),
        "NoOfQMarkInURL": url.count("?"),
        "NoOfAmpersandInURL": url.count("&"),
        "NoOfOtherSpecialCharsInURL": special_chars,
        "SpacialCharRatioInURL": special_chars / max(url_length, 1),
        "IsHTTPS": int(parsed.scheme.lower() == "https"),

        # New domain features
        "HostnameLength": len(domain),
        "SubdomainCount": max(0, len(parts) - 2),
        "HostnameDigitCount": sum(c.isdigit() for c in domain),
        "HostnameHyphenCount": domain.count("-"),

        # New path features
        "PathLength": len(path),
        "PathSegmentCount": len([p for p in path.split("/") if p]),
        "PathDigitCount": sum(c.isdigit() for c in path),
        "PathSpecialCharCount": sum(c in string.punctuation for c in path),

        # New query features
        "QueryLength": len(query),
        "QueryParameterCount": query.count("&") + (1 if query else 0),
        "QueryDigitCount": sum(c.isdigit() for c in query),

        # Suspicious-word feature
        "SuspiciousWordCount": suspicious_word_count
    }
