"""Tests for SAT encoding and receipt signing or verification."""

from __future__ import annotations

import os

from cdllm.verify.certificate import build_receipt, sign, verify_receipt, verify_signature
from cdllm.verify.sat_encoder import FiringClause, encode_clauses_to_cnf


def _fc(cid, route, pol, w, pos=(), neg=()):
    return FiringClause(clause_id=cid, route_class=route, polarity=pol, weight=w, positive_literal_ids=pos, negative_literal_ids=neg)


def test_encode_cnf_structure(tmp_path):
    literals = [1, 0, 1, 0]
    clauses = [_fc(0, 1, 1, 2, pos=(0,), neg=(1,)), _fc(1, 0, 1, 1, pos=(2,))]
    out = encode_clauses_to_cnf(clauses, literals, label=1, n_classes=2, write_dimacs_path=tmp_path / "x.cnf")
    assert out["num_vars"] >= len(literals)
    assert out["class_scores"][1] == 2
    assert out["class_scores"][0] == 1
    # Unit clauses pin every literal.
    assert [1] in out["cnf_clauses"]  # literal 0 == 1 -> var 1 true
    assert [-2] in out["cnf_clauses"]  # literal 1 == 0 -> var 2 false


def test_receipt_sign_and_verify(tmp_path):
    key = b"cdllm-dev-key"
    clauses = [_fc(0, 1, 1, 3, pos=(0,)), _fc(2, 1, 1, 2, neg=(1,))]
    receipt = build_receipt(
        input_text="activate my new card",
        literal_vector=[1, 0, 1, 0],
        model_version_id="cdllm-tm-v0.1.0@deadbeef0000",
        route=1,
        route_name="card_activation",
        abstained=False,
        margin=4.0,
        firing_clauses=clauses,
        n_classes=3,
        cnf_path=tmp_path / "r.cnf",
        class_scores={0: 1, 1: 5, 2: 0},
        key=key,
    )
    assert verify_signature(receipt, key)
    res = verify_receipt(receipt, key=key, re_solve=False)
    assert res["signature_ok"]
    # argmax arithmetic: route 1 has the top score
    assert res["details"]["arithmetic"]


def test_tamper_detection(tmp_path):
    key = b"cdllm-dev-key"
    receipt = build_receipt(
        input_text="hi",
        literal_vector=[1, 1],
        model_version_id="m@1",
        route=0,
        route_name="r0",
        abstained=False,
        margin=1.0,
        firing_clauses=[_fc(0, 0, 1, 1, pos=(0,))],
        n_classes=2,
        cnf_path=tmp_path / "r.cnf",
        class_scores={0: 1, 1: 0},
        key=key,
    )
    tampered = receipt.fields_for_signing()
    tampered["route"] = 1
    new_sig = sign(tampered, key)
    assert new_sig != receipt.signature


def test_env_key_default(tmp_path, monkeypatch):
    monkeypatch.setenv("CDLLM_HMAC_KEY", "secret-key-xyz")
    receipt = build_receipt(
        input_text="x",
        literal_vector=[1],
        model_version_id="m@1",
        route=0,
        route_name="r0",
        abstained=False,
        margin=1.0,
        firing_clauses=[_fc(0, 0, 1, 1, pos=(0,))],
        n_classes=2,
        cnf_path=tmp_path / "r.cnf",
        class_scores={0: 1, 1: 0},
    )
    assert verify_receipt(receipt, re_solve=False)["signature_ok"]
