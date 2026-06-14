"""Tests for the clause-driven controller decision path."""

from __future__ import annotations

import numpy as np

from cdllm.control.controller import ESCALATE_ROUTE, ClauseDrivenController
from cdllm.features.binarize import Booleanizer
from cdllm.tm.coalesced import CoalescedTsetlinMachine


def _toy_controller(escalate_threshold=0.0, seed=0):
    rng = np.random.default_rng(seed)
    # Two well-separated clusters in a 6-d "embedding" space.
    n = 400
    X = np.vstack([rng.normal(0, 0.3, (n, 6)) + 2.0, rng.normal(0, 0.3, (n, 6)) - 2.0]).astype(np.float32)
    y = np.array([0] * n + [1] * n, dtype=np.int64)
    boolz = Booleanizer(n_bins=4)
    B = boolz.fit_transform(X)
    tm = CoalescedTsetlinMachine(
        n_clauses=80, T=60, s=5.0, n_states=100, epochs=30, seed=seed, batch_size=64
    ).fit(B, y)
    ctrl = ClauseDrivenController(None, boolz, tm, ["route_a", "route_b"], escalate_threshold=escalate_threshold)
    return ctrl, X, y


def test_decide_from_embeddings_routes():
    ctrl, X, y = _toy_controller()
    decisions = ctrl.decide_from_embeddings(["a"] * len(X), X)
    acc = np.mean([d.route == int(yi) for d, yi in zip(decisions, y)])
    assert acc > 0.9


def test_decide_with_receipt(tmp_path):
    ctrl, X, y = _toy_controller()
    d = ctrl.decide_with_embedding("query", X[0], write_receipt=True, cnf_dir=tmp_path)
    assert d.receipt is not None
    assert d.receipt.route == d.route
    assert d.receipt.signature
    assert isinstance(d.firing_clause_ids, list)


def test_escalation_on_high_threshold():
    # An impossibly high margin threshold forces every decision to escalate.
    ctrl, X, y = _toy_controller(escalate_threshold=10**9)
    decisions = ctrl.decide_from_embeddings(["a"] * 20, X[:20])
    assert all(d.route == ESCALATE_ROUTE and d.abstained for d in decisions)
    assert all(d.route_name == "escalate_to_human" for d in decisions)
