"""Small synthetic URL set for TESTS ONLY.

It checks that the pipeline runs end to end. It is not training data, and a
model trained on it means nothing: real models come from train.py on a real
dataset.
"""

import random

SAFE_DOMAINS = ["google.com", "github.com", "wikipedia.org", "bbc.co.uk", "stackoverflow.com",
                "python.org", "kaspi.kz", "egov.kz", "apple.com", "microsoft.com", "amazon.com"]
SAFE_PATHS = ["", "/", "/about", "/docs/intro", "/news/world", "/search?q=weather", "/wiki/Cat", "/en-us"]
PHISH_TEMPLATES = [
    "http://{brand}-{word}-{n}.{tld}/{word}.php?id={n}",
    "http://{ip}/{brand}/{word}/index.html",
    "https://{brand}.com.{word}-{n}.{tld}/{word}",
    "http://secure-{brand}-{word}.{tld}/{word}/{word}?session={hex}",
    "http://bit.ly/{hex}",
    "http://{hex}.{tld}/{brand}//{word}",
    "http://user@{brand}-{word}.{tld}:8080/{word}",
]
BRANDS = ["paypal", "apple", "netflix", "microsoft", "amazon", "binance", "kaspi"]
WORDS = ["login", "verify", "account", "secure", "update", "signin", "billing", "unlock"]
TLDS = ["xyz", "top", "tk", "icu", "online", "site"]


def make(n_each=200, seed=7):
    rnd = random.Random(seed)
    urls, labels = [], []
    for _ in range(n_each):
        d = rnd.choice(SAFE_DOMAINS)
        sub = rnd.choice(["", "www.", "en.", "docs."])
        urls.append(f"https://{sub}{d}{rnd.choice(SAFE_PATHS)}")
        labels.append(0)
        t = rnd.choice(PHISH_TEMPLATES)
        urls.append(t.format(
            brand=rnd.choice(BRANDS), word=rnd.choice(WORDS), n=rnd.randint(1, 9999), tld=rnd.choice(TLDS),
            ip=".".join(str(rnd.randint(1, 254)) for _ in range(4)),
            hex="".join(rnd.choice("0123456789abcdef") for _ in range(rnd.randint(6, 16))),
        ))
        labels.append(1)
    return urls, labels
