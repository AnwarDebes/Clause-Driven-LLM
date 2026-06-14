#!/usr/bin/env python
"""Write the LaTeX \\input fragments the paper pulls its numbers from.

Reads the locked result files and emits paper/numbers.tex (macros),
paper/tab_headline.tex (the headline table), paper/app_receipt.tex (a worked
receipt), and paper/app_hparams.tex (hyperparameters). Keeping every number in
generated fragments means the prose never hard-codes a metric.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PAPER = ROOT / "paper"
RES = ROOT / "results"


def _load(p, default=None):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else default


def pct(x, nd=1):
    return f"{x*100:.{nd}f}\\%"


def main() -> None:
    head = _load(RES / "tables" / "headline.json", {})
    bl_clinc = _load(RES / "baselines" / "clinc150__sbert__seed42.json", {})
    bl_bank = _load(RES / "baselines" / "banking77__sbert__seed42.json", {})
    rec = _load(RES / "receipts" / "clinc150__sbert__seed42__receipts.json", {})
    ed = _load(RES / "editable" / "clinc150__sbert__seed42__editable.json", {})
    abl = _load(RES / "ablations" / "neg_sampling.json", {})

    cl = head.get("clinc150__sbert", {})
    bk = head.get("banking77__sbert", {})

    def hmean(entry, k, d=float("nan")):
        return entry.get(k, {}).get("mean", d) if entry else d

    clinc_tm = hmean(cl, "test_accuracy")
    clinc_lr = (bl_clinc.get("models", {}).get("logreg", {}) or {}).get("test_accuracy", float("nan"))
    bank_tm = hmean(bk, "test_accuracy")
    bank_lr = (bl_bank.get("models", {}).get("logreg", {}) or {}).get("test_accuracy", float("nan"))

    macros = {
        "clincTMacc": pct(clinc_tm),
        "clincLRacc": pct(clinc_lr),
        "clincgap": f"{(clinc_lr - clinc_tm)*100:.1f}",
        "clincrandacc": pct(((abl.get("results", {}) or {}).get("random", {}) or {}).get("test_accuracy", float("nan"))),
        "clincoosauroc": pct(hmean(cl, "oos_auroc")),
        "clincoosLR": pct((bl_clinc.get("models", {}).get("logreg", {}) or {}).get("oos_auroc", float("nan"))),
        "clincselacc": pct(hmean(cl, "selective_acc_at_80cov")),
        "clincmedlits": f"{cl.get('clause_stats', {}).get('median_literals', float('nan')):.0f}",
        "clincnclauses": f"{cl.get('clause_stats', {}).get('n_clauses', 0)}",
        "bankTMacc": pct(bank_tm),
        "bankgap": f"{(bank_lr - bank_tm)*100:.1f}",
        "clinclexacc": pct(hmean(head.get("clinc150__lexical", {}), "test_accuracy")),
        "banklexacc": pct(hmean(head.get("banking77__lexical", {}), "test_accuracy")),
        "receiptn": str(rec.get("summary", {}).get("n", 0)),
        "receiptmed": f"{rec.get('summary', {}).get('verify_latency_ms', {}).get('p50', 0):.1f}\\,ms",
        "receipttail": f"{rec.get('summary', {}).get('verify_latency_ms', {}).get('p95', 0):.1f}\\,ms",
        "receiptbuild": f"{rec.get('summary', {}).get('build_latency_ms', {}).get('p50', 0) / 1000.0:.2f}\\,s",
        "receiptbytes": f"{rec.get('summary', {}).get('receipt_bytes', {}).get('p50', 0) / 1024.0:.1f}\\,KB",
        "editk": str(ed.get("summary", {}).get("k_targets", 0)),
        "edittofix": pct(ed.get("summary", {}).get("edit_to_fix_rate", float("nan")), 0),
        "editrecallbefore": pct(ed.get("summary", {}).get("mean_test_recall_before", float("nan"))),
        "editrecallafter": pct(ed.get("summary", {}).get("mean_test_recall_after", float("nan"))),
        "editcost": (lambda v: "0.00" if abs(v) < 0.005 else f"{v:+.2f}")(
            (ed.get("summary", {}).get("mean_global_test_acc_after", 0) - ed.get("summary", {}).get("global_test_acc_before", 0)) * 100
        ),
    }
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (PAPER / "numbers.tex").write_text("\n".join(lines) + "\n")

    # Headline table.
    def row(name, ds_key, bl):
        e = head.get(ds_key, {})
        acc = e.get("test_accuracy", {})
        f1 = e.get("test_macro_f1", {})
        oos = e.get("oos_auroc", {})
        models = bl.get("models", {}) if bl else {}

        def pm(d):
            return f"{d['mean']*100:.2f}\\,$\\pm$\\,{d['std']*100:.2f}" if d else "--"

        def b(m, k):
            return f"{models.get(m, {}).get(k, float('nan'))*100:.2f}" if models.get(m, {}).get(k) is not None else "--"

        oos_cell = pm(oos) if oos else "--"
        return [
            f"\\textbf{{TM (ours)}} & {name} & {pm(acc)} & {pm(f1)} & {oos_cell} \\\\",
            f"Logistic regression & {name} & {b('logreg','test_accuracy')} & {b('logreg','test_macro_f1')} & {b('logreg','oos_auroc')} \\\\",
            f"Linear SVM & {name} & {b('linear_svm','test_accuracy')} & {b('linear_svm','test_macro_f1')} & -- \\\\",
            f"k-NN & {name} & {b('knn','test_accuracy')} & {b('knn','test_macro_f1')} & -- \\\\",
        ]

    tab = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Routing accuracy, macro-F1, and out-of-scope AUROC (percent). TM is the mean $\pm$ std over five seeds; baselines use the identical frozen embedding (seed 42). Out-of-scope AUROC is defined for CLINC150 only.}",
        r"\label{tab:headline}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Method & Dataset & Accuracy & Macro-F1 & OOS AUROC \\",
        r"\midrule",
    ]
    tab += row("CLINC150", "clinc150__sbert", bl_clinc)
    tab.append(r"\midrule")
    tab += row("Banking77", "banking77__sbert", bl_bank)
    tab += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (PAPER / "tab_headline.tex").write_text("\n".join(tab) + "\n")

    # Worked receipt (from the receipt example).
    ex = rec.get("example", {}) if rec else {}
    dec = ex.get("decision", {})
    r = dec.get("receipt", {})
    if r:
        body = (
            f"\\begin{{lstlisting}}\n"
            f"input_text        : {dec.get('input_text','')[:60]}\n"
            f"route             : {r.get('route_name','')} (id {r.get('route','')})\n"
            f"margin            : {r.get('margin','')}\n"
            f"firing clauses    : {len(r.get('firing_clause_ids',[]))} (e.g. {r.get('firing_clause_ids',[])[:6]})\n"
            f"model_version_id  : {r.get('model_version_id','')}\n"
            f"literal_vec_hash  : {str(r.get('literal_vector_hash',''))[:32]}...\n"
            f"signature (HMAC)  : {str(r.get('signature',''))[:32]}...\n"
            f"verification      : signature_ok={ex.get('verification',{}).get('signature_ok')} "
            f"sat_ok={ex.get('verification',{}).get('sat_ok')}\n"
            f"\\end{{lstlisting}}\n"
        )
    else:
        body = "Receipt example not yet generated.\n"
    (PAPER / "app_receipt.tex").write_text(body)

    # Hyperparameters appendix.
    cs = cl.get("clause_stats", {})
    hp = (
        f"clauses $C={cs.get('n_clauses','4000')}$, threshold $T=4000$, specificity $s=8$, "
        f"$256$ automaton states, $8$-bin quantile thermometer (presence encoding for the lexical "
        f"ablation), hardest-competitor feedback, batch $128$, $40$ epochs, GPU backend, five seeds. "
        f"Full values in \\filepath{{configs/}} and the run metrics under \\filepath{{results/runs/}}.\n"
    )
    (PAPER / "app_hparams.tex").write_text(hp)

    print("wrote numbers.tex, tab_headline.tex, app_receipt.tex, app_hparams.tex")
    print(json.dumps(macros, indent=2))


if __name__ == "__main__":
    main()
