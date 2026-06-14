# Novelty audit: Clause-Driven-LLM

Date of literature scan: 2026-06-13. This document records the intersection
audit behind the novelty claim, following the convention used in the sibling
projects (`graphtm-cbr/research`, `clauseguard-llm-graphtm/docs/novelty_audit.md`).
The claim is narrow and specific: the contribution is the combination of axes
below, not any single axis.

## The four axes

1. **Direction.** The Tsetlin Machine drives the LLM (an upstream control
   policy that routes, abstains, and escalates), rather than the LLM driving or
   bootstrapping the Tsetlin Machine, and rather than the Tsetlin Machine
   auditing the LLM's output after the fact.
2. **Substrate.** A flat Coalesced Tsetlin Machine over the frozen embedding of
   the input, learning a propositional control policy shared across all routes.
3. **Auditability.** A signed, SAT-checkable clause receipt per decision, and a
   clause vote margin used as the abstain / escalate-to-human knob.
4. **Editability.** The policy is human-editable, and the edit-to-fix effect of
   single clause edits is measured (the upstream analogue of counterfactual
   recourse).

## Prior art, by camp

**Tsetlin Machines for text and the LLM-TM interface.** Granmo 2018 (the
Tsetlin Machine); Glimsdal and Granmo 2021 (Coalesced Multi-Output TM, the model
used here); Abeyrathna et al. 2020 (integer-weighted clauses); Saha et al. 2023,
Bhattarai et al., Yadav et al. (interpretable rules for NLP, sentiment, fake
news); Bhattarai et al. 2023 (Tsetlin Machine word embeddings). The closest
single paper is Gao, Yadav et al. 2026 ("LLM-Guided Semantic Bootstrapping for
Interpretable Text Classification with Tsetlin Machines"), which runs the
interaction in the opposite direction: an LLM generates synthetic sub-intent
data that bootstraps a TM text classifier. None of these use a TM as the runtime
control policy of an LLM agent.

**LLM routing and cascades.** RouteLLM (Ong et al. 2024), and the 2025-2026
routing line (DiSRouter, RerouteGuard, SEAR, IPR). All learn opaque neural or
preference-trained routers; none expose an auditable propositional policy, a
per-decision certificate, or an editable rule set.

**LLM guardrails.** NeMo Guardrails (Rebedea et al. 2023), Llama Guard (Meta
2024-2025), and the broad 2025 guardrails literature. These filter or steer with
neural classifiers or hand-written rule DSLs; none learn a clause policy over LLM
embeddings, none emit a SAT-checkable receipt, and none measure clause-edit
recourse.

**Selective prediction and out-of-scope detection.** Hendrycks and Gimpel 2017
(maximum softmax probability, the baseline here); the CLINC150 out-of-scope line
(Larson et al. 2019 and successors). These provide the abstention baseline the
clause vote margin is compared against; none are clause-based or editable.

**Receipts and counterfactual recourse in this lab.** ClauseGuard (clause
receipts and evidence-graph recourse for output verification) and graphtm-cbr
(graph-edit recourse for molecules). Clause-Driven-LLM reuses the receipt
machinery and the recourse framing, but applies them upstream to the control
policy itself, which neither sibling does.

## Conclusion

The intersection of (TM-drives-LLM direction) x (Coalesced TM over frozen
embeddings) x (SAT-checkable receipt + margin abstention) x (measured editable-
policy recourse) is, per this scan, unoccupied in the 2026 literature. The
honest scope is that none of the individual axes is new; the combination, and
its framing as an auditable, editable control layer for LLM agents, is.
