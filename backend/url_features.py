
import re
import string
import ipaddress

from urllib.parse import urlsplit, urlunsplit


def normalize_url(url):
    url = str(url).strip()

    if not url:
        return "http://"

    if "://" not in url:
        url = "http://" + url

    parsed = urlsplit(url)

    # Remove www. from the hostname
    netloc = parsed.netloc

    if netloc.lower().startswith("www."):
        netloc = netloc[4:]

    # Treat / and an empty root path identically
    path = "" if parsed.path == "/" else parsed.path

    normalized = urlunsplit((
        parsed.scheme,
        netloc,
        path,
        parsed.query,
        parsed.fragment
    ))

    return normalized


def extract_url_features(url):

    url = normalize_url(url)
    parsed = urlsplit(url)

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
