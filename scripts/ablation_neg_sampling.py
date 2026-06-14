#!/usr/bin/env python
"""Ablate the negative-sampling rule at the locked configuration.

Trains the CLINC150 controller with random single-negative sampling and with
hardest-competitor sampling, all else equal, to quantify how much the
margin-style update matters at 150 classes. Writes
results/ablations/neg_sampling.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cdllm.features.binarize import Booleanizer  # noqa: E402
from cdllm.tm.coalesced import CoalescedTsetlinMachine  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="clinc150")
    ap.add_argument("--n-bins", type=int, default=8)
    ap.add_argument("--n-clauses", type=int, default=4000)
    ap.add_argument("--T", type=int, default=4000)
    ap.add_argument("--s", type=float, default=8.0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    d = np.load(ROOT / "results" / "embeddings" / f"{args.dataset}__sbert.npz", allow_pickle=True)
    b = Booleanizer(n_bins=args.n_bins)
    Btr = b.fit_transform(d["Xtrain"])
    Bva = b.transform(d["Xval"])
    Bte = b.transform(d["Xtest"])
    out = {}
    for neg in ["random", "hardest"]:
        m = CoalescedTsetlinMachine(
            n_clauses=args.n_clauses, T=args.T, s=args.s, n_states=256,
            epochs=args.epochs, seed=args.seed, batch_size=args.batch_size, neg_sampling=neg,
        )
        m.fit(Btr, d["ytrain"], X_val=Bva, y_val=d["yval"], eval_every=5, backend="auto")
        acc = float((m.predict(Bte) == d["ytest"]).mean())
        out[neg] = {"test_accuracy": acc, "best_val_acc": float(getattr(m, "best_val_acc_", float("nan")))}
        print(neg, out[neg])

    out_dir = ROOT / "results" / "ablations"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "neg_sampling.json").write_text(json.dumps({"dataset": args.dataset, "config": vars(args), "results": out}, indent=2))
    print("saved", out_dir / "neg_sampling.json")


if __name__ == "__main__":
    main()
