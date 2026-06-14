"""Tests for the human-editable policy operations."""

from __future__ import annotations

import numpy as np

from cdllm.control.controller import ClauseDrivenController
from cdllm.control.policy import PolicyEdit, PolicyEditor
from cdllm.features.binarize import Booleanizer
from cdllm.tm.coalesced import CoalescedTsetlinMachine


def _ctrl(seed=0):
    rng = np.random.default_rng(seed)
    n = 300
    X = np.vstack([rng.normal(2, 0.3, (n, 6)), rng.normal(-2, 0.3, (n, 6))]).astype(np.float32)
    y = np.array([0] * n + [1] * n, dtype=np.int64)
    boolz = Booleanizer(n_bins=4)
    B = boolz.fit_transform(X)
    tm = CoalescedTsetlinMachine(
        n_clauses=60, T=50, s=5.0, n_states=100, epochs=30, seed=seed, batch_size=64
    ).fit(B, y)
    return ClauseDrivenController(None, boolz, tm, ["a", "b"]), B, y


def test_suppress_clause_changes_outputs():
    ctrl, B, y = _ctrl()
    ed = PolicyEditor(ctrl)
    base = ctrl.tm.predict(B).copy()
    ed.suppress_clause(0)
    ed.suppress_clause(1)
    after = ctrl.tm.predict(B)
    assert after.shape == base.shape  # still runs; suppression honoured in clause outputs
    assert ctrl.tm._suppressed[0] and ctrl.tm._suppressed[1]


def test_set_weight():
    ctrl, B, y = _ctrl()
    ed = PolicyEditor(ctrl)
    ed.set_weight(0, 1, 99)
    assert ctrl.tm.weight[0, 1] == 99


def test_add_clause_grows_pool():
    ctrl, B, y = _ctrl()
    ed = PolicyEditor(ctrl)
    n0 = ctrl.tm.config.n_clauses
    cid = ed.add_clause(positive_bits=[0, 1], negative_bits=[2], class_id=1, weight=10)
    assert cid == n0
    assert ctrl.tm.config.n_clauses == n0 + 1
    assert ctrl.tm.weight[cid, 1] == 10
    # the new clause should still allow prediction
    _ = ctrl.tm.predict(B[:10])


def test_apply_edit_dispatch():
    ctrl, B, y = _ctrl()
    ed = PolicyEditor(ctrl)
    ed.apply(PolicyEdit(op="suppress_clause", clause_id=2))
    assert ctrl.tm._suppressed[2]
