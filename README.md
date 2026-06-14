<div align="center">

<img src="assets/banner.svg" alt="Clause-Driven-LLM" width="100%" />

# Clause-Driven-LLM

**An interpretable Tsetlin Machine control layer that routes, abstains, and stays auditable for LLM agents.**

[![release](https://img.shields.io/badge/release-v0.1.0-0b6e6e.svg)](https://github.com/AnwarDebes/Clause-Driven-LLM/releases/tag/v0.1.0)
[![python](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](pyproject.toml)
[![license](https://img.shields.io/badge/license-MIT-black.svg)](LICENSE)
[![tests](https://img.shields.io/badge/tests-30%20passing-2a9d8f.svg)](tests)
[![paper](https://img.shields.io/badge/paper-report.pdf-b31b1b.svg)](paper/report.pdf)

</div>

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

This is the upstream counterpart to two sibling projects: ClauseGuard (which audits an LLM's output after the fact) and graphtm-cbr (counterfactual recourse over molecular graphs). Here the clauses act *before* the model, on the control decision itself.

## Results in brief

On identical frozen `all-MiniLM-L6-v2` embeddings, five seeds, mean over seeds:

| Metric | Clause policy (ours) | Logistic regression | Notes |
|---|---|---|---|
| CLINC150 routing accuracy | **94.2%** (±0.2) | 95.6% | gap 1.5 points; TM beats kNN (89.9%) |
| Banking77 routing accuracy | **92.1%** (±0.2) | 92.8% | gap 0.6 points |
| CLINC150 out-of-scope AUROC (escalate) | **94.0%** (vote margin) | 96.2% (max softmax) | no extra calibration head |
| Selective accuracy at 80% coverage | **99.3%** | -- | abstain on the low-margin 20% |
| Receipt verification latency (median) | **5.6 ms** | -- | 100% verify (signature + Glucose 4 SAT) |
| Clauses / median literals per clause | 4000 / 7 | -- | a compact, readable policy |

The honest framing: the clause policy trails a neural router by one to two points of accuracy and returns, in exchange, an audit trail and an edit handle for every decision. The frozen LLM embedding matters: a lexical (token-presence) backend reaches only 82.8% on CLINC150. Full locked numbers, confidence intervals, and figures are in [`paper/report.pdf`](paper/report.pdf).

## Install

```bash
pip install -e .            # core: numpy, numba, scikit-learn
pip install -e ".[embed]"   # add the sentence-transformer backend (needs torch)
pip install -e ".[sat,plots,dev]"
```

The Tsetlin Machine training and the audit path run on the core install. The embedding precompute step needs the `embed` extra; the SAT replay of receipts needs the `sat` extra (python-sat).

## Quickstart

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
python scripts/download_data.py                       # CLINC150 + Banking77
bash scripts/run_all_seeds.sh                         # embeddings, 5-seed training, baselines, receipts, editing
python scripts/make_paper_inputs.py                   # write the paper number macros
cd paper && pdflatex report && bibtex report && pdflatex report && pdflatex report
```

See the end-to-end demonstration where the clause decision drives a local LLM:

```bash
~/myenv/bin/python scripts/demo_llm_in_loop.py        # routes queries, escalates OOS, prints receipts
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
  data/        CLINC150 and Banking77 loaders
  llm/         minimal Ollama client for the end-to-end demonstration
scripts/       download, precompute, train, baselines, receipts, editing, aggregate, figures, demo
tests/         pytest suite (TM learns XOR, receipts sign and verify, policy edits, ...)
paper/         LaTeX source, bibliography, figures, compiled PDF
docs/          novelty audit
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
