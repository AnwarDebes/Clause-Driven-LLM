#!/usr/bin/env python
"""Evaluate human-editable policy recourse (fast, cached-clause-output version).

Picks the ``--k`` worst-recall intents on validation, searches a bounded set of
single clause edits (suppress a clause that drives a misroute, or reweight a
clause toward the intent), keeps the edit that most improves validation recall
without regressing global validation accuracy, then reports the effect on the
held-out test split. This is the upstream analogue of the counterfactual recourse
in the sibling projects: the operator edits the control policy, not the input.

Clause outputs for the evaluation splits are computed once; each candidate edit
is a rank-one update to the class-score matrix, so the whole search is array
arithmetic rather than repeated full predictions. The edits and their semantics
match :mod:`cdllm.control.policy`.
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


def _scores(co, W):
    return co @ W


def _recall(pred, y, c):
    mask = y == c
    if not mask.any():
        return float("nan")
    return float((pred[mask] == c).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="clinc150")
    ap.add_argument("--featurizer", default="sbert")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--max-candidates", type=int, default=24)
    ap.add_argument("--acc-tolerance", type=float, default=0.002)
    ap.add_argument("--runs-dir", default=str(ROOT / "results" / "runs"))
    ap.add_argument("--emb-dir", default=str(ROOT / "results" / "embeddings"))
    args = ap.parse_args()

    run_dir = Path(args.runs_dir) / f"{args.dataset}__{args.featurizer}__seed{args.seed}"
    tm = CoalescedTsetlinMachine.load(run_dir / "tm.npz")
    boolz = Booleanizer.load(run_dir / "booleanizer.npz")
    intents = json.loads((run_dir / "intents.json").read_text())

    emb = np.load(Path(args.emb_dir) / f"{args.dataset}__sbert.npz", allow_pickle=True)
    Btr = boolz.transform(emb["Xtrain"]).astype(bool)
    ytr = np.asarray(emb["ytrain"])
    Bva = boolz.transform(emb["Xval"])
    yva = np.asarray(emb["yval"])
    Bte = boolz.transform(emb["Xtest"])
    yte = np.asarray(emb["ytest"])

    # Clause outputs computed once (int8 -> int32 for the matmuls).
    co_va = tm._clause_outputs(Bva).astype(np.int32)  # [Nval, C_clauses]
    co_te = tm._clause_outputs(Bte).astype(np.int32)
    W0 = tm.weight.copy()  # [C_clauses, K]
    Bva_b = Bva.astype(bool)
    Bte_b = Bte.astype(bool)
    p_all = Btr.mean(0)  # base rate of each Boolean feature on the training set

    base_S_va = _scores(co_va, W0)
    base_S_te = _scores(co_te, W0)
    val_recall = np.array([_recall(base_S_va.argmax(1), yva, c) for c in range(tm.n_classes)])
    targets = list(np.argsort(np.nan_to_num(val_recall, nan=1.0))[: args.k])

    global_acc_va0 = float((base_S_va.argmax(1) == yva).mean())
    global_acc_te0 = float((base_S_te.argmax(1) == yte).mean())

    rows = []
    fixed = 0
    for c in targets:
        S_va = base_S_va
        S_te = base_S_te
        test_recall_before = _recall(S_te.argmax(1), yte, c)

        # Candidate edits, scored on validation by rank-one updates. The primary
        # operation is adding one hand-authored clause: the conjunction of the
        # embedding bits most characteristic of this intent, voting for it. It
        # only adds positive votes for the target, so global harm stays small.
        pred_va = S_va.argmax(1)
        base_recall = _recall(pred_va, yva, c)
        cmask = yva == c
        tmask = ytr == c
        cands = []  # each: (kind, payload)
        if cmask.any() and tmask.any():
            # Discriminative bits from the intent's TRAINING examples (an operator
            # authoring a rule looks at examples of the intent), not the small
            # validation slice; the apply decision is still gated on validation.
            disc = Btr[tmask].mean(0) - p_all
            top_bits = [int(k) for k in np.argsort(-disc)[:6] if disc[k] > 0.15]
            bump = max(50, int(2 * np.abs(W0[:, c]).max()))
            for size in (2, 3, 4):
                if len(top_bits) >= size:
                    bits = tuple(top_bits[:size])
                    for w in (bump, bump * 2):
                        cands.append(("add", (bits, w)))
            # Also keep the reweight and suppress options as fallbacks.
            wrong_mask = cmask & (pred_va != c)
            if wrong_mask.any():
                fire_rate = co_va[wrong_mask].mean(0)
                for j in np.argsort(-(fire_rate * (W0[:, c] >= 0)))[:6]:
                    if fire_rate[j] > 0:
                        cands.append(("reweight", (int(j), int(W0[j, c]) + bump)))
                for j in np.argsort(-(fire_rate * (W0[:, c] < 0)))[:6]:
                    if fire_rate[j] > 0:
                        cands.append(("suppress", (int(j), 0)))

        def apply_va(kind, payload, S):
            if kind == "add":
                bits, w = payload
                fire = Bva_b[:, list(bits)].all(1).astype(np.int32)
                S2 = S.copy(); S2[:, c] += w * fire; return S2
            if kind == "reweight":
                j, nw = payload
                S2 = S.copy(); S2[:, c] += co_va[:, j] * (nw - W0[j, c]); return S2
            j, _ = payload
            return S - np.outer(co_va[:, j], W0[j, :])

        best = None
        best_gain = 0.0
        for kind, payload in cands[: args.max_candidates]:
            S_new = apply_va(kind, payload, S_va)
            pred_new = S_new.argmax(1)
            gain = _recall(pred_new, yva, c) - base_recall
            new_acc = float((pred_new == yva).mean())
            if gain > best_gain and new_acc >= global_acc_va0 - args.acc_tolerance:
                best_gain = gain
                best = (kind, payload)

        edits = []
        if best is not None:
            kind, payload = best
            if kind == "add":
                bits, w = payload
                fv = Bva_b[:, list(bits)].all(1).astype(np.int32)
                ft = Bte_b[:, list(bits)].all(1).astype(np.int32)
                S_va = S_va.copy(); S_va[:, c] += w * fv
                S_te = S_te.copy(); S_te[:, c] += w * ft
                names = " AND ".join(boolz.name_bit(b) for b in bits)
                edits.append(f"add clause ({names}) -> class {c} weight {w}")
            elif kind == "reweight":
                j, nw = payload
                S_va = S_va.copy(); S_va[:, c] += co_va[:, j] * (nw - W0[j, c])
                S_te = S_te.copy(); S_te[:, c] += co_te[:, j] * (nw - W0[j, c])
                edits.append(f"set weight of clause {j} for class {c} to {nw}")
            else:
                j, _ = payload
                S_va = S_va - np.outer(co_va[:, j], W0[j, :])
                S_te = S_te - np.outer(co_te[:, j], W0[j, :])
                edits.append(f"suppress clause {j}")

        test_recall_after = _recall(S_te.argmax(1), yte, c)
        global_acc_te_after = float((S_te.argmax(1) == yte).mean())
        improved = test_recall_after > test_recall_before + 1e-9
        fixed += int(improved)
        rows.append({
            "class": int(c), "intent": intents[int(c)] if int(c) < len(intents) else str(c),
            "val_recall_before": float(base_recall), "val_recall_after": float(_recall(S_va.argmax(1), yva, c)),
            "test_recall_before": test_recall_before, "test_recall_after": test_recall_after,
            "edits": edits, "global_test_acc_after": global_acc_te_after, "improved_on_test": bool(improved),
        })

    valid = [r for r in rows if r["test_recall_before"] == r["test_recall_before"]]
    summary = {
        "dataset": args.dataset, "featurizer": args.featurizer, "seed": args.seed,
        "k_targets": len(targets), "max_edits": 1,
        "edit_to_fix_rate": fixed / max(1, len(valid)),
        "mean_test_recall_before": float(np.nanmean([r["test_recall_before"] for r in valid])),
        "mean_test_recall_after": float(np.nanmean([r["test_recall_after"] for r in valid])),
        "global_test_acc_before": global_acc_te0,
        "mean_global_test_acc_after": float(np.mean([r["global_test_acc_after"] for r in rows])) if rows else global_acc_te0,
    }
    out_dir = ROOT / "results" / "editable"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.dataset}__{args.featurizer}__seed{args.seed}__editable.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
