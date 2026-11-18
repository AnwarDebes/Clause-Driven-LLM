<div align="center">

<img src="assets/banner.svg" alt="Clause-Driven-LLM" width="100%" />

# Clause-Driven-LLM

**An interpretable Tsetlin Machine control layer that routes, abstains, and stays auditable for LLM agents.**

[![release](https://img.shields.io/badge/release-v0.1.0-0b6e6e.svg)](https://github.com/AnwarDebes/Clause-Driven-LLM/releases/tag/v0.1.0)
[![python](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](pyproject.toml)
[![license](https://img.shields.io/badge/license-MIT-black.svg)](LICENSE)
[![tests](https://img.shields.io/badge/tests-30%20passing-2a9d8f.svg)](tests)
[![paper](https://img.shields.io/badge/paper-report.pdf-b31b1b.svg)](paper/report.pdf)

▶ See this project in the film *Show Its Work*: https://youtu.be/pefnyZ-oCcM?t=1117

▶ Watch it in 44 seconds: https://anwardebes.github.io/shorts/#router

</div>

Clause-Driven-LLM is the routing and escalation layer of an LLM agent, built as a Tsetlin Machine instead of a neural classifier. It reads the frozen embedding of each query, picks the expert or tool with a vote over readable AND-rules, hands low-margin queries to a person before the LLM answers, and signs a receipt for each decision that a SAT solver can replay. On CLINC150 it routes 94.2% of queries correctly, 1.5 points behind logistic regression on the same embeddings (`paper/numbers.tex`). It is a research prototype (v0.1.0) with a report in [`paper/report.pdf`](paper/report.pdf).

---

## What this is

An LLM agent is rarely a single model. In front of the model sits a **control layer**: a router that decides which expert, tool, or system prompt should handle each query, and a guardrail that decides when to refuse or escalate. Today that control layer is itself an opaque neural classifier. That is awkward exactly where it matters, because EU AI Act Article 13 (transparency) and Article 14 (human oversight), in force for high-risk deployers from August 2026, ask a deployer to interpret and effectively oversee each automated decision. A softmax router cannot supply that.

Clause-Driven-LLM replaces the opaque control layer with a transparent one. A **Coalesced Tsetlin Machine** learns a set of weighted conjunctive clauses over the **frozen embedding** of the input, and that clause policy drives the agent:

- it **routes** the query to the right expert or tool (the argmax of the clause votes),
- it **abstains and escalates to a human** when the vote margin is low,
- it emits a **signed, SAT-checkable receipt** for every decision, and
- it stays **editable**: an operator can read the clauses and change them by hand to fix a class of routing errors.

The language model is never fine-tuned. The policy is learned on top of the embedding the agent already computes, so it adds almost nothing at serving time.

## Why a Tsetlin Machine

A Tsetlin Machine learns propositional logic: each clause is a plain AND of conditions like `emb[217] >= 0.31`. That makes the whole control policy three things at once that a neural router is not:

1. **Auditable.** Every decision is the OR of a handful of named clauses, and each comes with a machine-checkable certificate.
2. **Editable.** The operator can suppress a clause, reweight it, or add a hand-written rule, and measure the effect.
3. **Cheap.** Inference is integer vote-counting over bits.

This is the upstream counterpart to two sibling projects: [ClauseGuard](https://github.com/AnwarDebes/clauseguard) (which audits an LLM's output after the fact) and [graphtm-cbr](https://github.com/AnwarDebes/graphtm-cbr) (counterfactual recourse over molecular graphs). Here the clauses act *before* the model, on the control decision itself.

## Results in brief

On identical frozen `all-MiniLM-L6-v2` embeddings. Clause-policy numbers are the mean over five seeds (`results/tables/headline.json`), the baselines are one run with seed 42 (`results/baselines/`), and the receipt numbers cover 200 receipts (`results/receipts/clinc150__sbert__seed42__receipts.json`). The paper macros are in `paper/numbers.tex`.

| Metric | Clause policy (ours) | Logistic regression | Notes |
|---|---|---|---|
| CLINC150 routing accuracy | **94.2%** (±0.2) | 95.6% | gap 1.5 points; TM beats kNN (89.9%) |
| Banking77 routing accuracy | **92.1%** (±0.2) | 92.8% | gap 0.6 points |
| CLINC150 out-of-scope AUROC (escalate) | **94.0%** (vote margin) | 96.2% (max softmax) | no extra calibration head |
| Selective accuracy at 80% coverage | **99.3%** | -- | abstain on the low-margin 20% |
| Receipt verification latency (median) | **5.6 ms** | -- | 100% verify (signature + Glucose 4 SAT) |
| Clauses / median literals per clause | 4000 / 7 | -- | CLINC150; a compact, readable policy |

The honest framing: the clause policy trails a neural router by one to two points of accuracy and returns, in exchange, an audit trail and an edit handle for every decision. The frozen LLM embedding matters: a lexical (token-presence) backend reaches only 82.8% on CLINC150. Full locked numbers, confidence intervals, and figures are in [`paper/report.pdf`](paper/report.pdf).

## Install

```bash
git clone https://github.com/AnwarDebes/Clause-Driven-LLM
cd Clause-Driven-LLM
pip install -e .            # core: numpy, scipy, numba, scikit-learn, tqdm
pip install -e ".[embed]"   # add the sentence-transformer backend (needs torch)
pip install -e ".[sat,plots,dev]"
```

The Tsetlin Machine training and the audit path run on the core install. The embedding precompute step needs the `embed` extra; the SAT replay of receipts needs the `sat` extra (python-sat). Training uses torch on a GPU when one is available and falls back to the numba CPU kernel otherwise.

## Quickstart

Needs the `embed` extra for the MiniLM encoder, and the `sat` extra if you want the receipt's DIMACS file written to `results/receipts/`.

```python
import numpy as np
from cdllm import build_featurizer, Booleanizer, CoalescedTsetlinMachine, ClauseDrivenController

texts = ["activate my new card", "what's my flight status", "translate hello to french"]
labels = np.array([0, 1, 2])

feat = build_featurizer("sbert")            # frozen MiniLM encoder
emb = feat.encode(texts)
boolz = Booleanizer(n_bins=8).fit(emb)
tm = CoalescedTsetlinMachine(n_clauses=4000, T=4000, s=8.0, epochs=40).fit(boolz.transform(emb), labels)

ctrl = ClauseDrivenController(feat, boolz, tm, route_names=["card", "travel", "language"], escalate_threshold=2.0)
decision = ctrl.decide("help me book a hotel in oslo", write_receipt=True)
print(decision.route_name, decision.margin, decision.abstained)
print(decision.receipt.signature[:16])      # signed, SAT-checkable
```

## Reproduce the paper

```bash
pip install -e ".[embed,sat,plots,dev]"
export PY=python PYEMBED=python    # the scripts default to server paths (/opt/conda/bin/python, ~/myenv/bin/python)
bash scripts/run_all_seeds.sh      # download data, embeddings, 5-seed sweep, ablation, then scripts/finalize.sh
```

`scripts/run_all_seeds.sh` downloads CLINC150 and Banking77 (`scripts/download_data.py`), precomputes the embeddings, runs the sweep and the negative-sampling ablation, and then calls `scripts/finalize.sh`, which runs the baselines, receipts and editing evaluation, writes the paper number macros (`scripts/make_paper_inputs.py`), draws the figures, and compiles `paper/report.pdf` with pdflatex and bibtex.

> **Known gap:** the dataset loaders (`src/cdllm/data/`) are not in the repository yet, because the `data/` line in `.gitignore` also matched that folder. Until they are added, `scripts/precompute_embeddings.py`, `scripts/eval_receipts.py` and `tests/test_data.py` stop with `ModuleNotFoundError: No module named 'cdllm.data'`. The Quickstart above does not need them.

See the end-to-end demonstration where the clause decision drives a local LLM. It loads the trained run from `results/runs/clinc150__sbert__seed42/` (written by the sweep) and talks to an Ollama server on `localhost:11434` (default model `gemma4:12b`); without Ollama, or with `--no-llm`, it routes only:

```bash
python scripts/demo_llm_in_loop.py --escalate-threshold 1500   # routes queries, escalates OOS, prints receipts
```

The clause policy picks the route, the route picks the LLM's system prompt, and a
low-margin query is escalated instead of answered (full transcript in
[`docs/demo_transcript.txt`](docs/demo_transcript.txt)):

```
QUERY:    how do i say good morning in japanese
ROUTE:    translate -> domain 'language'  (margin 6760)   FIRED: 417 clauses
LLM:      To say "Good morning" in Japanese: おはようございます (Ohayo gozaimasu) ...
RECEIPT:  route=translate margin=6760 sig=70d65e1d5f4ea38f...

QUERY:    what is the airspeed velocity of an unladen swallow
DECISION: escalate to human (margin 584 below threshold 1500)
RECEIPT:  route=escalate_to_human margin=584 sig=b6cc53a968ffb334...
```

## Repository layout

```
src/cdllm/
  features/    frozen-LLM featurisers (sbert, ollama, lexical) + quantile booleniser
  tm/          Coalesced Multi-Class Tsetlin Machine (numba-parallel training, numpy inference)
  control/     the clause-driven controller and the human-editable policy
  verify/      signed, SAT-checkable clause receipts
  eval/        metrics (bootstrap CIs, risk-coverage, OOS) and JSONL logging
  data/        CLINC150 and Banking77 loaders (not committed yet, see the known gap above)
  llm/         minimal Ollama client for the end-to-end demonstration
  utils/       file IO and seeding helpers
configs/       dataset configs (CLINC150, Banking77)
scripts/       download, precompute, train, baselines, receipts, editing, aggregate, figures, demo
results/       locked result files (tables, baselines, receipts, editing, ablation)
tests/         pytest suite (TM learns XOR, receipts sign and verify, policy edits, ...)
paper/         LaTeX source, bibliography, figures, compiled PDF
docs/          novelty audit and the demo transcript
```

## How it works

1. **Frozen LLM features.** A sentence encoder maps the query to a vector. No fine-tuning.
2. **Booleanisation.** Each embedding dimension is quantile thermometer-encoded into bits, so a literal reads `emb[d] >= tau`.
3. **Clause policy.** A Coalesced Tsetlin Machine learns weighted clauses shared across all routes; the route is the argmax of the clause votes and the margin is the confidence.
4. **Decision head.** Route if confident, escalate to a human if not, and emit a signed receipt with the firing clauses and a DIMACS CNF for SAT replay.
5. **Editing.** An operator fixes a class of routing errors by suppressing, reweighting, or adding clauses, with the effect measured on held-out data.

## Citation

```bibtex
@software{debes2026clausedrivenllm,
  title  = {Clause-Driven-LLM: An Interpretable Tsetlin Machine Control Layer for LLM Agent Routing and Escalation},
  author = {Debes, Anwar},
  year   = {2026},
  url    = {https://github.com/AnwarDebes/Clause-Driven-LLM}
}
```

## License

MIT. See [LICENSE](LICENSE).
