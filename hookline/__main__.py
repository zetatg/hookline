"""Score URLs from the command line:  python -m hookline URL [URL ...]"""

import argparse
import sys
from pathlib import Path

from . import model
from .explain import explain

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "docs" / "model.json"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hookline", description="Score URLs for phishing risk (URL text only; nothing is visited).")
    ap.add_argument("urls", nargs="+")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--reasons", type=int, default=3, help="how many reasons to show (default 3)")
    args = ap.parse_args(argv)

    try:
        m = model.load(args.model)
    except FileNotFoundError:
        print(f"No model at {args.model}. Run: python get_data.py && python train.py", file=sys.stderr)
        return 2
    except ValueError as err:
        print(err, file=sys.stderr)
        return 2

    worst = 0.0
    for url in args.urls:
        r = model.score(m, url)
        worst = max(worst, r["probability"])
        verdict = "PHISHING" if r["probability"] >= 0.8 else "SUSPICIOUS" if r["probability"] >= 0.5 else "LOOKS OK"
        print(f"{r['probability']:6.1%}  {verdict:<10}  {url}")
        for reason in explain(r["contributions"], args.reasons):
            print(f"          · {reason}")
    return 1 if worst >= 0.5 else 0


if __name__ == "__main__":
    sys.exit(main())
