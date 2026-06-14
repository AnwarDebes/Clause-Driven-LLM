#!/usr/bin/env python
"""Measure clause-receipt latency and verify replay correctness.

For a trained run, builds a signed receipt for each of ``--n`` test decisions,
times the build and the verification, and checks that every receipt verifies
(signature and argmax arithmetic, plus SAT replay when ``python-sat`` is
installed). Writes a summary to ``results/receipts/<run>__receipts.json``.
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

from cdllm.control.controller import ClauseDrivenController  # noqa: E402
from cdllm.data import load_dataset  # noqa: E402
from cdllm.eval.metrics import latency_percentiles  # noqa: E402
from cdllm.features.binarize import Booleanizer  # noqa: E402
from cdllm.tm.coalesced import CoalescedTsetlinMachine  # noqa: E402
from cdllm.verify.certificate import verify_receipt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="clinc150")
    ap.add_argument("--featurizer", default="sbert")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--runs-dir", default=str(ROOT / "results" / "runs"))
    ap.add_argument("--emb-dir", default=str(ROOT / "results" / "embeddings"))
    args = ap.parse_args()

    run_dir = Path(args.runs_dir) / f"{args.dataset}__{args.featurizer}__seed{args.seed}"
    tm = CoalescedTsetlinMachine.load(run_dir / "tm.npz")
    boolz = Booleanizer.load(run_dir / "booleanizer.npz")
    intents = json.loads((run_dir / "intents.json").read_text())
    ds = load_dataset(args.dataset, ROOT / "data")
    emb = np.load(Path(args.emb_dir) / f"{args.dataset}__{args.featurizer}.npz", allow_pickle=True)
    Xte = emb["Xtest"]

    controller = ClauseDrivenController(None, boolz, tm, intents, escalate_threshold=0.0)
    cnf_dir = Path(ROOT / "results" / "receipts" / f"{args.dataset}__{args.featurizer}__seed{args.seed}")
    cnf_dir.mkdir(parents=True, exist_ok=True)

    n = min(args.n, len(Xte))
    build_ms: list[float] = []
    verify_ms: list[float] = []
    sig_ok = 0
    sat_ok = 0
    sizes: list[int] = []
    example = None

    for i in range(n):
        text = ds.test_texts[i]
        t0 = time.perf_counter()
        decision = controller.decide_with_embedding(text, Xte[i], write_receipt=True, cnf_dir=cnf_dir)
        build_ms.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        res = verify_receipt(decision.receipt, re_solve=True)
        verify_ms.append((time.perf_counter() - t1) * 1000.0)
        sig_ok += int(res["signature_ok"])
        sat_ok += int(res["sat_ok"])
        sizes.append(len(json.dumps(decision.to_dict()["receipt"])))
        if example is None:
            example = {"decision": decision.to_dict(), "verification": res}

    summary = {
        "dataset": args.dataset,
        "featurizer": args.featurizer,
        "seed": args.seed,
        "n": n,
        "signature_ok_rate": sig_ok / n,
        "sat_ok_rate": sat_ok / n,
        "build_latency_ms": latency_percentiles(build_ms),
        "verify_latency_ms": latency_percentiles(verify_ms),
        "receipt_bytes": latency_percentiles(sizes),
    }
    out_dir = ROOT / "results" / "receipts"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{args.dataset}__{args.featurizer}__seed{args.seed}__receipts.json", "w") as f:
        json.dump({"summary": summary, "example": example}, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
