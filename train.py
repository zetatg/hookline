#!/usr/bin/env python3
"""Train the phishing URL model and export it for the web demo.

    python train.py                                  # PhiUSIIL from get_data.py
    python train.py --csv my.csv --url-col url --label-col label --phish phishing
"""

import argparse
import json
import sys
from pathlib import Path

from hookline import data, model

ROOT = Path(__file__).parent


def metrics_markdown(model_dict, metrics, source):
    rows = ["| Model | Accuracy | Precision | Recall | F1 | ROC AUC |", "| --- | --- | --- | --- | --- | --- |"]
    for r in metrics["results"]:
        rows.append(f"| {r['model']} | {r['accuracy']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['roc_auc']:.3f} |")
    c = metrics["results"][0]["confusion"]
    top = sorted(zip(model_dict["feature_names"], model_dict["coef"]), key=lambda t: -abs(t[1]))[:10]
    return "\n".join([
        "# Model metrics",
        "",
        f"Trained {model_dict['trained_at']} on `{source}`: {metrics['n_urls']:,} unique URLs "
        f"({model_dict['phishing_share']:.0%} phishing), {model_dict['test_size']:,} held out for testing.",
        "",
        *rows,
        "",
        f"Logistic regression confusion matrix (test set): {c['tp']:,} phishing caught, {c['fn']:,} missed, "
        f"{c['fp']:,} safe URLs wrongly flagged, {c['tn']:,} safe URLs passed.",
        "",
        "## Strongest features (standardised coefficients)",
        "",
        "| Feature | Weight | Pushes toward |",
        "| --- | --- | --- |",
        *[f"| `{n}` | {w:+.2f} | {'phishing' if w > 0 else 'safe'} |" for n, w in top],
        "",
    ])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train the hookline phishing URL model.")
    ap.add_argument("--csv", default=str(ROOT / "data" / "phiusiil.csv"))
    ap.add_argument("--preset", choices=sorted(data.PRESETS), default="phiusiil")
    ap.add_argument("--url-col")
    ap.add_argument("--label-col")
    ap.add_argument("--phish", help="label value that means phishing")
    ap.add_argument("--limit", type=int, help="randomly sample at most N URLs (faster experiments)")
    ap.add_argument("--no-benchmark", action="store_true", help="skip the gradient-boosting comparison")
    ap.add_argument("--out", default=str(ROOT / "docs" / "model.json"))
    args = ap.parse_args(argv)

    preset = data.PRESETS[args.preset]
    cols = dict(url_col=args.url_col or preset["url_col"], label_col=args.label_col or preset["label_col"],
                phish=args.phish or preset["phish"])

    if not Path(args.csv).exists():
        print(f"{args.csv} not found. Run: python get_data.py", file=sys.stderr)
        return 1

    print(f"Loading {args.csv} …")
    try:
        urls, labels = data.load_csv(args.csv, limit=args.limit, **cols)
    except ValueError as err:
        print(f"{err}\nUse --preset generic or set --url-col / --label-col / --phish.", file=sys.stderr)
        return 1
    problems = data.sanity_check(urls, labels)
    if problems:
        print("Refusing to train:\n  - " + "\n  - ".join(problems), file=sys.stderr)
        return 1
    print(f"{len(urls):,} unique URLs, {sum(labels):,} phishing. Training …")

    model_dict, metrics = model.train(urls, labels, benchmark=not args.no_benchmark)
    model.save(model_dict, args.out)
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "metrics.md").write_text(metrics_markdown(model_dict, metrics, Path(args.csv).name), encoding="utf-8")

    for r in metrics["results"]:
        print(f"  {r['model']:<32} acc {r['accuracy']:.3f}  prec {r['precision']:.3f}  "
              f"rec {r['recall']:.3f}  F1 {r['f1']:.3f}  AUC {r['roc_auc']:.3f}")
    print(f"Saved model to {args.out} and metrics to docs/metrics.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
