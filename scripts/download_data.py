#!/usr/bin/env python
"""Download the CLINC150 and Banking77 datasets into ``data/``.

CLINC150 comes from the official ``clinc/oos-eval`` repository (the ``full``
configuration with the out-of-scope pool); Banking77 comes from the PolyAI
``task-specific-datasets`` repository. Both are small text files.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SOURCES = {
    "clinc150_data_full.json": "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json",
    "banking77_train.csv": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv",
    "banking77_test.csv": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        dest = data_dir / name
        if dest.exists():
            print("exists:", dest)
            continue
        print("downloading", url)
        urllib.request.urlretrieve(url, dest)
        print("  saved", dest, f"({dest.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
