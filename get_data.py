#!/usr/bin/env python3
"""Download the PhiUSIIL Phishing URL Dataset (UCI, CC BY 4.0) into data/.

235,795 URLs: about 134k legitimate and 101k phishing.
Source: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
"""

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
PAGE = "https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset"
DEST = Path(__file__).with_name("data")


def main() -> int:
    DEST.mkdir(exist_ok=True)
    print(f"Downloading {URL} …")
    try:
        req = urllib.request.Request(URL, headers={"User-Agent": "hookline/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            blob = resp.read()
    except OSError as err:
        print(f"Download failed: {err}\n\nDownload the zip manually from:\n  {PAGE}\n"
              f"and extract the CSV into {DEST}/", file=sys.stderr)
        return 1

    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        csvs = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csvs:
            print(f"No CSV inside the zip: {zf.namelist()}", file=sys.stderr)
            return 1
        out = DEST / "phiusiil.csv"
        out.write_bytes(zf.read(csvs[0]))
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print("Next: python train.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
