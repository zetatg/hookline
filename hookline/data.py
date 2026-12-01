"""Load labelled URL datasets from CSV into (urls, labels) with 1 = phishing."""

from __future__ import annotations

import csv
import random
import sys

# Known public datasets. "phish" is the label value that means phishing.
PRESETS = {
    # PhiUSIIL Phishing URL Dataset (UCI, CC BY 4.0): label 1 = legitimate, 0 = phishing
    "phiusiil": {"url_col": "URL", "label_col": "label", "phish": "0"},
    # Generic CSV with columns url,label and label phishing/legitimate or 1/0
    "generic": {"url_col": "url", "label_col": "label", "phish": "phishing"},
}

# Sanity check: these must never come out labelled as phishing.
KNOWN_SAFE = ("google.com", "wikipedia.org", "github.com", "microsoft.com", "apple.com")


def load_csv(path, url_col="url", label_col="label", phish="phishing", limit=None, seed=42):
    """Read a CSV and return deduplicated (urls, labels)."""
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    seen, urls, labels = set(), [], []
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = {url_col, label_col} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"column(s) {sorted(missing)} not in CSV; found {reader.fieldnames}")
        for row in reader:
            url = (row[url_col] or "").strip()
            if not url or url in seen:
                continue
            seen.add(url)
            urls.append(url)
            labels.append(int(str(row[label_col]).strip().lower() == str(phish).lower()))

    if limit and len(urls) > limit:
        idx = random.Random(seed).sample(range(len(urls)), limit)
        urls = [urls[i] for i in idx]
        labels = [labels[i] for i in idx]
    return urls, labels


def sanity_check(urls, labels):
    """Warn when the label mapping looks inverted or classes are missing."""
    problems = []
    if not urls:
        problems.append("dataset is empty")
    elif len(set(labels)) < 2:
        problems.append("only one class found: check the label column and phishing value")
    flagged_safe = [u for u, y in zip(urls, labels) if y == 1 and any(
        u.lower().rstrip("/").endswith(("//" + d, "//www." + d)) for d in KNOWN_SAFE)]
    if flagged_safe:
        problems.append(f"well-known safe sites are labelled phishing ({flagged_safe[:3]}): "
                        "the label mapping is probably inverted")
    return problems
