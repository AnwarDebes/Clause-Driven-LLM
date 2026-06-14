#!/usr/bin/env python
"""Aggregate per-seed run metrics into locked headline tables.

Reads every ``results/runs/<dataset>__<featurizer>__seed*/metrics.json``, groups
by (dataset, featurizer), and reports the mean and standard deviation across
seeds together with a percentile bootstrap confidence interval, following the
five-seed rigor protocol (never headline a single best seed). Writes a JSON
summary and a LaTeX-ready table fragment to ``results/tables/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cdllm.eval.metrics import bootstrap_ci  # noqa: E402

METRIC_KEYS = [
    "test_accuracy",
    "test_macro_f1",
    "oos_auroc",
    "oos_recall_at_95prec",
    "selective_acc_at_80cov",
    "aurc",
    "train_seconds",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", default=str(ROOT / "results" / "runs"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "tables"))
    args = ap.parse_args()

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for metrics_file in sorted(Path(args.runs_dir).glob("*/metrics.json")):
        m = json.loads(metrics_file.read_text())
        groups[(m["dataset"], m["featurizer"])].append(m)

    summary: dict[str, dict] = {}
    for (dataset, feat), runs in sorted(groups.items()):
        key = f"{dataset}__{feat}"
        entry: dict = {"n_seeds": len(runs), "seeds": sorted(r["seed"] for r in runs)}
        for mk in METRIC_KEYS:
            vals = [r[mk] for r in runs if mk in r and r[mk] == r[mk]]  # drop NaN
            if not vals:
                continue
            mean, lo, hi = bootstrap_ci(vals)
            entry[mk] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "ci95_lo": lo,
                "ci95_hi": hi,
                "values": [float(v) for v in vals],
            }
        # Clause-set size from the first run (deterministic across seeds in scale).
        if "clause_stats" in runs[0]:
            entry["clause_stats"] = runs[0]["clause_stats"]
        summary[key] = entry

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "headline.json", "w") as f:
        json.dump(summary, f, indent=2)

    # LaTeX fragment.
    lines = [
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Dataset & Features & Accuracy & Macro-F1 & OOS AUROC \\",
        r"\midrule",
    ]
    for key, e in summary.items():
        ds, feat = key.split("__")

        def cell(mk):
            if mk not in e:
                return "--"
            return f"{e[mk]['mean']*100:.2f} $\\pm$ {e[mk]['std']*100:.2f}"

        oos = cell("oos_auroc") if "oos_auroc" in e else "--"
        lines.append(f"{ds} & {feat} & {cell('test_accuracy')} & {cell('test_macro_f1')} & {oos} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "headline_table.tex").write_text("\n".join(lines) + "\n")

    print(json.dumps(summary, indent=2))
    print("wrote", out_dir / "headline.json", "and", out_dir / "headline_table.tex")


if __name__ == "__main__":
    main()
