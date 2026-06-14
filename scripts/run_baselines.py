#!/usr/bin/env python
"""Train opaque baselines on the same frozen embeddings as the controller.

The point of comparison is honesty about the interpretability cost. Logistic
regression, a linear SVM, and k-NN all consume the identical frozen embedding
the Tsetlin Machine sees, so any accuracy gap is the price of the clause-based,
auditable, editable policy, not a difference in features. For CLINC150 the
maximum softmax probability of the logistic-regression head is the standard
out-of-scope baseline (Hendrycks and Gimpel, 2017) that the clause vote margin
is compared against.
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

from cdllm.eval.metrics import auroc, label_accuracy, macro_f1, recall_at_precision  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="clinc150")
    ap.add_argument("--featurizer", default="sbert")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--emb-dir", default=str(ROOT / "results" / "embeddings"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "baselines"))
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import LinearSVC

    d = np.load(Path(args.emb_dir) / f"{args.dataset}__{args.featurizer}.npz", allow_pickle=True)
    Xtr, ytr, Xte, yte = d["Xtrain"], d["ytrain"], d["Xtest"], d["ytest"]
    n_classes = int(ytr.max()) + 1
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    out: dict = {"dataset": args.dataset, "featurizer": args.featurizer, "seed": args.seed, "models": {}}

    def record(name, clf, msp=False):
        t = time.time()
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        rec = {
            "test_accuracy": label_accuracy(yte, pred),
            "test_macro_f1": macro_f1(yte, pred, n_classes=n_classes),
            "train_seconds": time.time() - t,
        }
        if msp and hasattr(clf, "predict_proba"):
            proba_in = clf.predict_proba(Xte).max(axis=1)
            correct = (pred == yte).astype(int)
            np.savez_compressed(
                Path(args.out_dir) / f"{args.dataset}__{args.featurizer}__seed{args.seed}__{name}_curves.npz",
                msp_test=proba_in,
                correct_test=correct,
            )
            if "Xoos_test" in d:
                proba_oos = clf.predict_proba(d["Xoos_test"]).max(axis=1)
                is_oos = np.concatenate([np.zeros(len(proba_in)), np.ones(len(proba_oos))])
                score = -np.concatenate([proba_in, proba_oos])  # high = more OOS
                rec["oos_auroc"] = auroc(is_oos, score)
                rec["oos_recall_at_95prec"] = recall_at_precision(is_oos, score, min_precision=0.95)
        out["models"][name] = rec
        print(name, json.dumps(rec))

    record("logreg", LogisticRegression(max_iter=1000, C=10.0, n_jobs=-1), msp=True)
    record("linear_svm", LinearSVC(C=1.0))
    record("knn", KNeighborsClassifier(n_neighbors=10, n_jobs=-1))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{args.dataset}__{args.featurizer}__seed{args.seed}.json", "w") as f:
        json.dump(out, f, indent=2)
    print("saved", out_dir / f"{args.dataset}__{args.featurizer}__seed{args.seed}.json")


if __name__ == "__main__":
    main()
