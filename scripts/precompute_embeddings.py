#!/usr/bin/env python
"""Precompute and cache frozen-LLM embeddings for a dataset.

Embeddings are computed once per (dataset, featurizer) pair and cached as a
compressed ``.npz`` so that the multi-seed Tsetlin Machine training runs (which
live in a different conda environment) never need to load the language model.

Run the sentence-transformer backend from an environment with torch, e.g.::

    ~/myenv/bin/python scripts/precompute_embeddings.py --dataset clinc150 --featurizer sbert

The lexical backend has no heavy dependency and runs anywhere.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cdllm.data import load_dataset  # noqa: E402
from cdllm.features import build_featurizer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["clinc150", "banking77"], required=True)
    ap.add_argument("--featurizer", choices=["sbert", "ollama", "lexical"], default="sbert")
    ap.add_argument("--model", default=None, help="override model name for sbert/ollama")
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "embeddings"))
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    ds = load_dataset(args.dataset, args.data_dir)
    print("dataset:", ds.summary())

    kwargs = {}
    if args.model:
        kwargs["model" if args.featurizer == "ollama" else "model_name"] = args.model
    feat = build_featurizer(args.featurizer, **kwargs)

    # Lexical backend must be fit on the training text before encoding.
    feat.fit(ds.train_texts)

    def enc(texts: list[str], tag: str) -> np.ndarray:
        t = time.time()
        arr = feat.encode(texts, batch_size=args.batch_size, show_progress=False)
        print(f"  encoded {tag}: {arr.shape} in {time.time() - t:.1f}s")
        return arr

    payload: dict[str, np.ndarray] = {}
    payload["Xtrain"] = enc(ds.train_texts, "train")
    payload["ytrain"] = ds.train_labels
    payload["Xval"] = enc(ds.val_texts, "val")
    payload["yval"] = ds.val_labels
    payload["Xtest"] = enc(ds.test_texts, "test")
    payload["ytest"] = ds.test_labels
    for split, texts in ds.oos.items():
        if texts:
            payload[f"Xoos_{split}"] = enc(texts, f"oos_{split}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_tag = args.featurizer if not args.model else f"{args.featurizer}-{args.model.replace(':', '_').replace('/', '_')}"
    out_path = out_dir / f"{args.dataset}__{feat_tag}.npz"
    np.savez_compressed(out_path, featurizer=feat.name, intents=np.array(ds.intents, dtype=object), **payload)
    print("saved:", out_path)


if __name__ == "__main__":
    main()
