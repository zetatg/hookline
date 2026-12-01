"""Turn feature contributions into plain-language reasons (shared with the web demo)."""

import json
from pathlib import Path

REASONS = json.loads((Path(__file__).resolve().parent.parent / "docs" / "reasons.json").read_text(encoding="utf-8"))


def explain(contributions, n=3, min_weight=0.25):
    """Top reasons pushing toward phishing, strongest first.

    A reason is shown only when it matches its wording: the feature is higher
    than usual (z > 0), or for HTTPS, when it's missing.
    """
    def fits(c):
        return c["value"] == 0 if c["name"] == "uses_https" else c["z"] > 0

    risky = sorted((c for c in contributions if c["weight"] >= min_weight and fits(c)), key=lambda c: -c["weight"])
    return [REASONS.get(c["name"], c["name"]) for c in risky[:n]]
