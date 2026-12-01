"""Lexical URL features for phishing detection.

Only the URL text is used: nothing is fetched, so scoring is instant and
safe. docs/features.js is a line-for-line port; tests/test_hookline.py keeps
the two in sync, because the browser demo uses the model trained here.
"""

from __future__ import annotations

import math
import re

# scheme://authority path ?query #fragment
URL_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*)://([^/?#]*)([^?#]*)(\?[^#]*)?(#.*)?$")
IPV4_RE = re.compile(r"^[0-9]{1,3}(\.[0-9]{1,3}){3}$")

SUSPICIOUS_WORDS = (
    "login", "log-in", "signin", "sign-in", "verify", "verification", "secure", "account",
    "update", "confirm", "password", "banking", "wallet", "unlock", "suspend", "billing",
    "invoice", "webscr", "recover", "authenticate", "support", "alert", "limited",
)
BRANDS = (
    "paypal", "apple", "icloud", "google", "gmail", "microsoft", "office365", "outlook",
    "amazon", "netflix", "facebook", "instagram", "whatsapp", "telegram", "binance",
    "coinbase", "metamask", "steam", "dhl", "fedex", "ebay", "chase", "wellsfargo", "kaspi",
)
SUSPICIOUS_TLDS = (
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "zip", "mov", "icu", "click", "link",
    "live", "buzz", "rest", "work", "monster", "cyou", "sbs", "cfd", "lol", "online", "site",
)
SHORTENERS = (
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "cutt.ly", "rb.gy", "ow.ly",
    "s.id", "shorturl.at", "tiny.cc", "buff.ly", "rebrand.ly",
)
SECOND_LEVEL = ("co", "com", "net", "org", "gov", "edu", "ac")  # e.g. co.uk, com.kz

FEATURE_NAMES = (
    "url_length", "host_length", "path_length", "query_length",
    "dots_in_host", "hyphens_in_host", "subdomain_count", "host_is_ip",
    "has_at", "has_port", "uses_https", "has_punycode",
    "digit_ratio", "special_chars", "query_params", "path_depth",
    "double_slash_in_path", "suspicious_words", "brand_not_in_domain",
    "suspicious_tld", "is_shortener", "host_entropy", "longest_token", "percent_encoded",
)


def parse(url: str) -> dict:
    """Split a URL into parts without normalising it (browsers would)."""
    text = url.strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", text):
        text = "http://" + text
    m = URL_RE.match(text)
    if not m:
        return {"scheme": "", "userinfo": "", "host": "", "port": "", "path": "", "query": "", "full": text}
    scheme, authority, path, query, _ = m.groups()
    userinfo = ""
    if "@" in authority:
        userinfo, authority = authority.rsplit("@", 1)
    host, port = authority, ""
    pm = re.match(r"^(.*):([0-9]+)$", authority)
    if pm:
        host, port = pm.group(1), pm.group(2)
    return {
        "scheme": scheme.lower(), "userinfo": userinfo, "host": host.lower().rstrip("."),
        "port": port, "path": path or "", "query": (query or "")[1:], "full": text,
    }


def registered_domain(host: str) -> str:
    """Approximate eTLD+1: last two labels, or three for co.uk-style suffixes."""
    labels = [p for p in host.split(".") if p]
    if len(labels) >= 3 and labels[-2] in SECOND_LEVEL and len(labels[-1]) == 2:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def entropy(text: str) -> float:
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(text)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


def extract(url: str) -> list[float]:
    """Feature vector in FEATURE_NAMES order."""
    p = parse(url)
    full, host, path, query = p["full"], p["host"], p["path"], p["query"]
    lower = full.lower()
    is_ip = bool(IPV4_RE.match(host))
    labels = [x for x in host.split(".") if x]
    domain = registered_domain(host)
    tld = labels[-1] if labels else ""
    rest = lower.replace(domain, "", 1) if domain else lower  # URL minus the real domain

    tokens = [t for t in re.split(r"[^a-z0-9]+", lower) if t]
    return [
        float(len(full)),
        float(len(host)),
        float(len(path)),
        float(len(query)),
        float(host.count(".")),
        float(host.count("-")),
        float(0 if is_ip else max(0, len(labels) - len(domain.split(".")))),
        float(is_ip),
        float(bool(p["userinfo"]) or "@" in path),
        float(bool(p["port"])),
        float(p["scheme"] == "https"),
        float("xn--" in host),
        sum("0" <= ch <= "9" for ch in full) / max(1, len(full)),
        float(sum(full.count(c) for c in "~!$*'(),;_|")),
        float(len([q for q in query.split("&") if q])),
        float(len([s for s in path.split("/") if s])),
        float("//" in path),
        float(sum(w in lower for w in SUSPICIOUS_WORDS)),
        float(any(b in rest for b in BRANDS) and not any(b in domain for b in BRANDS)),
        float(tld in SUSPICIOUS_TLDS),
        float(host in SHORTENERS or domain in SHORTENERS),
        round(entropy(host), 6),
        float(max((len(t) for t in tokens), default=0)),
        float(full.count("%")),
    ]
