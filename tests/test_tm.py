"""Tests for the Coalesced Tsetlin Machine: learning, determinism, persistence."""

from __future__ import annotations

import numpy as np

from cdllm.tm.coalesced import CoalescedTsetlinMachine


def _xor(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, size=(n, 2)).astype(np.uint8)
    y = (X[:, 0] ^ X[:, 1]).astype(np.int64)
    return X, y


def test_learns_xor():
    X, y = _xor()
    m = CoalescedTsetlinMachine(n_clauses=40, T=20, s=3.9, n_states=128, epochs=40, seed=42)
    m.fit(X[:1200], y[:1200])
    acc = float((m.predict(X[1200:]) == y[1200:]).mean())
    assert acc > 0.95, f"flat weighted TM should learn XOR, got {acc}"


def test_deterministic_under_seed():
    X, y = _xor(n=800)
    m1 = CoalescedTsetlinMachine(n_clauses=60, T=40, s=5.0, epochs=8, seed=7).fit(X, y)
    m2 = CoalescedTsetlinMachine(n_clauses=60, T=40, s=5.0, epochs=8, seed=7).fit(X, y)
    assert np.array_equal(m1.ta, m2.ta)
    assert np.array_equal(m1.weight, m2.weight)


def test_margin_and_scores_shapes():
    X, y = _xor(n=600)
    m = CoalescedTsetlinMachine(n_clauses=30, T=20, s=4.0, epochs=10, seed=1).fit(X, y)
    pred, margin, scores = m.predict_with_margin(X[:50])
    assert pred.shape == (50,)
    assert margin.shape == (50,)
    assert scores.shape == (50, 2)
    assert np.all(margin >= 0)


def test_clause_inspection_and_firing():
    X, y = _xor(n=600)
    m = CoalescedTsetlinMachine(n_clauses=30, T=20, s=4.0, epochs=15, seed=2).fit(X, y)
    lits = m.clause_literals(0)
    assert set(lits) == {"positive", "negative"}
    firing = m.firing_clauses(X[0].astype(np.float32))
    assert isinstance(firing, list)
    if firing:
        assert {"clause_id", "weights", "literals"} <= set(firing[0])


def test_save_load_roundtrip(tmp_path):
    X, y = _xor(n=600)
    m = CoalescedTsetlinMachine(n_clauses=30, T=20, s=4.0, epochs=10, seed=3).fit(X, y)
    p = tmp_path / "tm.npz"
    m.save(p)
    m2 = CoalescedTsetlinMachine.load(p)
    assert np.array_equal(m.predict(X[:100]), m2.predict(X[:100]))


def test_version_id_changes_with_weights():
    X, y = _xor(n=400)
    m = CoalescedTsetlinMachine(n_clauses=20, T=15, s=4.0, epochs=5, seed=4).fit(X, y)
    v1 = m.version_id()
    m.weight[0, 0] += 1
    assert m.version_id() != v1
