#!/usr/bin/env python
"""Generate every figure in the paper from the locked result files.

Each figure is written as both a PDF (for LaTeX) and a PNG (for quick viewing)
into ``paper/figures``. The script reads only files under ``results/`` so it can
be rerun any time the experiments are refreshed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cdllm.eval.metrics import risk_coverage_curve  # noqa: E402

FIGDIR = ROOT / "paper" / "figures"
RESULTS = ROOT / "results"

TEAL = "#0b6e6e"
ORANGE = "#d4762a"
GREY = "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, name):
    FIGDIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"{name}.{ext}", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("wrote", FIGDIR / f"{name}.pdf")


def _load_json(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def fig_accuracy():
    head = _load_json(RESULTS / "tables" / "headline.json")
    if not head:
        return
    datasets = []
    for key in head:
        if key.endswith("__sbert"):
            datasets.append(key.split("__")[0])
    datasets = sorted(set(datasets))
    methods = ["TM (ours)", "LogReg", "Linear SVM", "kNN"]
    colors = [TEAL, ORANGE, GREY, "#9a9a9a"]
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    width = 0.2
    x = np.arange(len(datasets))
    for mi, method in enumerate(methods):
        vals, errs = [], []
        for ds in datasets:
            if method == "TM (ours)":
                e = head.get(f"{ds}__sbert", {}).get("test_accuracy", {})
                vals.append(e.get("mean", np.nan) * 100)
                errs.append(e.get("std", 0) * 100)
            else:
                bl = _load_json(RESULTS / "baselines" / f"{ds}__sbert__seed42.json")
                key = {"LogReg": "logreg", "Linear SVM": "linear_svm", "kNN": "knn"}[method]
                v = bl["models"][key]["test_accuracy"] * 100 if bl else np.nan
                vals.append(v)
                errs.append(0)
        ax.bar(x + (mi - 1.5) * width, vals, width, label=method, color=colors[mi], yerr=errs, capsize=2)
    ax.set_xticks(x)
    ax.set_xticklabels([d.upper() for d in datasets])
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7, ncol=2, loc="lower center")
    ax.set_title("Routing accuracy on identical frozen embeddings")
    _save(fig, "fig_accuracy")


def fig_risk_coverage():
    tm_run = RESULTS / "runs" / "clinc150__sbert__seed42" / "test_pred.npz"
    bl_curve = RESULTS / "baselines" / "clinc150__sbert__seed42__logreg_curves.npz"
    if not tm_run.exists():
        return
    d = np.load(tm_run)
    correct = (d["pred"] == d["ytest"]).astype(int)
    cov, risk = risk_coverage_curve(correct, d["margin"])
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    ax.plot(cov * 100, risk * 100, color=TEAL, lw=2, label="TM clause margin (ours)")
    if bl_curve.exists():
        b = np.load(bl_curve)
        covb, riskb = risk_coverage_curve(b["correct_test"], b["msp_test"])
        ax.plot(covb * 100, riskb * 100, color=ORANGE, lw=2, ls="--", label="LogReg max softmax")
    ax.set_xlabel("Coverage (%)")
    ax.set_ylabel("Selective risk (%)")
    ax.set_title("Risk-coverage on CLINC150 in-scope test")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "fig_risk_coverage")


def fig_oos():
    head = _load_json(RESULTS / "tables" / "headline.json")
    bl = _load_json(RESULTS / "baselines" / "clinc150__sbert__seed42.json")
    e = head.get("clinc150__sbert", {}) if head else {}
    if "oos_auroc" not in e:
        return
    labels = ["TM margin\n(ours)", "LogReg\nmax softmax"]
    auroc_vals = [e["oos_auroc"]["mean"] * 100, bl["models"]["logreg"].get("oos_auroc", np.nan) * 100]
    rec_vals = [
        e.get("oos_recall_at_95prec", {}).get("mean", np.nan) * 100,
        bl["models"]["logreg"].get("oos_recall_at_95prec", np.nan) * 100,
    ]
    x = np.arange(2)
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.bar(x - 0.2, auroc_vals, 0.4, label="OOS AUROC", color=TEAL)
    ax.bar(x + 0.2, rec_vals, 0.4, label="Recall @ 95% prec", color=ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("%")
    ax.set_ylim(0, 100)
    ax.set_title("Out-of-scope escalation on CLINC150")
    ax.legend(fontsize=8)
    _save(fig, "fig_oos")


def fig_training():
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    plotted = False
    for seed in (42, 123, 456, 789, 1337):
        mfile = RESULTS / "runs" / f"clinc150__sbert__seed{seed}" / "metrics.json"
        m = _load_json(mfile)
        if not m or not m.get("history"):
            continue
        ep = [h["epoch"] for h in m["history"]]
        acc = [h["val_acc"] * 100 for h in m["history"]]
        ax.plot(ep, acc, lw=1.3, alpha=0.8, label=f"seed {seed}")
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title("CLINC150 training curves (5 seeds)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    _save(fig, "fig_training")


def fig_editable():
    ed = _load_json(RESULTS / "editable" / "clinc150__sbert__seed42__editable.json")
    if not ed:
        return
    rows = [r for r in ed["rows"] if r["test_recall_before"] == r["test_recall_before"]]
    rows = sorted(rows, key=lambda r: r["test_recall_before"])[:12]
    labels = [r["intent"][:14] for r in rows]
    before = [r["test_recall_before"] * 100 for r in rows]
    after = [r["test_recall_after"] * 100 for r in rows]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.barh(y - 0.2, before, 0.4, label="before edit", color=GREY)
    ax.barh(y + 0.2, after, 0.4, label="after 1 clause edit", color=TEAL)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Test recall (%)")
    ax.set_title("Editable policy: per-intent recall after one clause edit")
    ax.legend(fontsize=8, loc="lower right")
    _save(fig, "fig_editable")


def fig_receipt_latency():
    rec = _load_json(RESULTS / "receipts" / "clinc150__sbert__seed42__receipts.json")
    if not rec:
        return
    s = rec["summary"]
    stages = ["build", "verify"]
    p50 = [s["build_latency_ms"]["p50"], s["verify_latency_ms"]["p50"]]
    p95 = [s["build_latency_ms"]["p95"], s["verify_latency_ms"]["p95"]]
    x = np.arange(2)
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    ax.bar(x - 0.2, p50, 0.4, label="p50", color=TEAL)
    ax.bar(x + 0.2, p95, 0.4, label="p95", color=ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(["build (one-time)", "verify (auditor)"])
    ax.set_ylabel("Latency (ms, log scale)")
    ax.set_yscale("log")
    ax.set_title("Clause-receipt latency (CLINC150)")
    ax.legend(fontsize=8)
    for xi, v in zip([x[0] - 0.2, x[1] - 0.2], p50):
        ax.text(xi, v * 1.1, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", fontsize=7)
    _save(fig, "fig_receipt_latency")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    for fn in (fig_accuracy, fig_risk_coverage, fig_oos, fig_training, fig_editable, fig_receipt_latency):
        try:
            fn()
        except Exception as exc:  # keep going so a missing input never blocks the rest
            print(f"skip {fn.__name__}: {exc}")


if __name__ == "__main__":
    main()
