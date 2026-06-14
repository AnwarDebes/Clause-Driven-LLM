#!/usr/bin/env python
"""Train one clause-driven controller for a (dataset, featurizer, seed) triple.

Reads the precomputed embedding cache, booleanises it, trains the Coalesced
Tsetlin Machine with best-validation snapshotting, evaluates in-scope routing
and (for CLINC150) out-of-scope escalation, and writes the trained controller
plus a metrics record under ``results/runs/``.

Example::

    NUMBA_NUM_THREADS=96 python scripts/train_controller.py \
        --dataset clinc150 --featurizer sbert --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cdllm.eval.metrics import (  # noqa: E402
    aurc,
    auroc,
    label_accuracy,
    macro_f1,
    recall_at_precision,
    selective_accuracy_at_coverage,
)
from cdllm.features.binarize import Booleanizer  # noqa: E402
from cdllm.tm.coalesced import CoalescedTsetlinMachine  # noqa: E402
from cdllm.utils.seeding import seed_all  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["clinc150", "banking77"], required=True)
    ap.add_argument("--featurizer", default="sbert")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-bins", type=int, default=8)
    ap.add_argument("--n-clauses", type=int, default=4000)
    ap.add_argument("--T", type=int, default=4000)
    ap.add_argument("--s", type=float, default=8.0)
    ap.add_argument("--n-states", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--neg-sampling", default="hardest", choices=["hardest", "random"])
    ap.add_argument("--backend", default="auto", choices=["auto", "torch", "numba"])
    ap.add_argument("--emb-dir", default=str(ROOT / "results" / "embeddings"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "runs"))
    args = ap.parse_args()

    seed_all(args.seed)
    emb_path = Path(args.emb_dir) / f"{args.dataset}__{args.featurizer}.npz"
    d = np.load(emb_path, allow_pickle=True)
    intents = [str(x) for x in d["intents"]]

    boolz = Booleanizer(n_bins=args.n_bins)
    Btr = boolz.fit_transform(d["Xtrain"])
    Bva = boolz.transform(d["Xval"])
    Bte = boolz.transform(d["Xtest"])
    ytr, yva, yte = d["ytrain"], d["yval"], d["ytest"]

    tm = CoalescedTsetlinMachine(
        n_clauses=args.n_clauses,
        T=args.T,
        s=args.s,
        n_states=args.n_states,
        epochs=args.epochs,
        seed=args.seed,
        batch_size=args.batch_size,
        neg_sampling=args.neg_sampling,
    )
    t0 = time.time()
    tm.fit(Btr, ytr, X_val=Bva, y_val=yva, eval_every=2, backend=args.backend)
    train_s = time.time() - t0

    pred, margin, scores = tm.predict_with_margin(Bte)
    metrics = {
        "dataset": args.dataset,
        "featurizer": args.featurizer,
        "seed": args.seed,
        "n_bins": args.n_bins,
        "n_literals": int(2 * Btr.shape[1]),
        "config": tm.config.as_dict(),
        "train_seconds": train_s,
        "test_accuracy": label_accuracy(yte, pred),
        "test_macro_f1": macro_f1(yte, pred, n_classes=tm.n_classes),
        "best_val_acc": float(getattr(tm, "best_val_acc_", float("nan"))),
        "clause_stats": tm.clause_stats(),
        "model_version_id": tm.version_id(),
        "history": getattr(tm, "history_", []),
    }

    # Out-of-scope escalation (CLINC150 only): margin is the escalate score.
    if "Xoos_test" in d:
        Boos = boolz.transform(d["Xoos_test"])
        _, oos_margin, _ = tm.predict_with_margin(Boos)
        # In-scope items should have high margin (answer), OOS low margin (escalate).
        is_oos = np.concatenate([np.zeros(len(margin)), np.ones(len(oos_margin))])
        escalate_score = -np.concatenate([margin, oos_margin])  # high = more OOS
        metrics["oos_auroc"] = auroc(is_oos, escalate_score)
        metrics["oos_recall_at_95prec"] = recall_at_precision(is_oos, escalate_score, min_precision=0.95)
        correct = (pred == yte).astype(int)
        metrics["selective_acc_at_80cov"] = selective_accuracy_at_coverage(correct, margin, coverage=0.8)
        metrics["aurc"] = aurc(correct, margin)

    out_dir = Path(args.out_dir) / f"{args.dataset}__{args.featurizer}__seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tm.save(out_dir / "tm.npz")
    boolz.save(out_dir / "booleanizer.npz")
    np.savez_compressed(out_dir / "test_pred.npz", pred=pred, margin=margin, scores=scores, ytest=yte)
    if "Xoos_test" in d:
        _, oos_margin, _ = tm.predict_with_margin(boolz.transform(d["Xoos_test"]))
        np.savez_compressed(out_dir / "oos_pred.npz", oos_margin=oos_margin)
    with open(out_dir / "intents.json", "w") as f:
        json.dump(intents, f)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps({k: v for k, v in metrics.items() if k not in ("config", "clause_stats")}, indent=2))
    print("saved:", out_dir)


if __name__ == "__main__":
    main()
