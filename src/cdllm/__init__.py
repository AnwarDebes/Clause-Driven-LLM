"""Clause-Driven-LLM: an interpretable Tsetlin Machine control layer for LLMs.

Clause-Driven-LLM learns a transparent propositional policy, a set of weighted
conjunctive clauses, over the frozen embedding of an input string, and uses that
policy to drive an LLM agent: which expert or tool to route to, and when to
abstain and escalate to a human. Every decision carries a SAT-checkable, signed
receipt, and the whole policy is human-editable.

Public API::

    from cdllm import (
        ClauseDrivenController,   # the control layer
        CoalescedTsetlinMachine,  # the clause learner
        Booleanizer,              # embedding -> Boolean literals
        build_featurizer,         # frozen-LLM feature backends
        ClauseReceipt,            # signed, SAT-checkable receipt
        PolicyEditor,             # human-editable policy recourse
    )

Everything else stays sub-module qualified (cdllm.eval, cdllm.data,
cdllm.verify, cdllm.llm).
"""

from __future__ import annotations

__version__ = "0.1.0"

from .control.controller import ClauseDrivenController, Decision
from .control.policy import PolicyEditor, greedy_clause_fix
from .features.binarize import Booleanizer
from .features.featurizer import build_featurizer
from .tm.coalesced import CoalescedTsetlinMachine, TMConfig
from .verify.certificate import ClauseReceipt, build_receipt, verify_receipt

__all__ = [
    "ClauseDrivenController",
    "Decision",
    "CoalescedTsetlinMachine",
    "TMConfig",
    "Booleanizer",
    "build_featurizer",
    "ClauseReceipt",
    "build_receipt",
    "verify_receipt",
    "PolicyEditor",
    "greedy_clause_fix",
    "__version__",
]
