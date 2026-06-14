"""Signed, SAT-checkable receipt for one clause-driven control decision.

A :class:`ClauseReceipt` is the audit artefact that turns a routing or
escalation decision into something a non-AI reviewer can verify. It records the
hashes of the input and its Boolean encoding, the model version, the chosen
route and confidence margin, the exact clauses that fired, the per-class vote
arithmetic, and a path to a DIMACS CNF that replays the firing pattern. The
whole record is HMAC-SHA-256 signed with a deployer-held key.

Two independent checks are available to an auditor:

1. **Signature**: with the key, confirm the record was not tampered with.
2. **SAT replay plus arithmetic**: with or without the key, confirm the firing
   pattern is consistent with the recorded input (SAT) and that the recorded
   route is the argmax of the recorded class scores (arithmetic).

This mirrors ``clauseguard-llm-graphtm/src/clauseguard/verify/certificate.py``;
the difference is that the audited object is an upstream control decision (which
route, answer or escalate) rather than a downstream output verdict.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..utils.io import canonical_json, sha256_of
from .sat_encoder import FiringClause, encode_clauses_to_cnf, solve_cnf

log = logging.getLogger(__name__)

_DEFAULT_KEY_ENV = "CDLLM_HMAC_KEY"
_DEFAULT_KEY = "cdllm-dev-key"


@dataclass(frozen=True)
class ClauseReceipt:
    """Signed audit record for one control decision.

    Attributes:
        input_text: The raw input string (kept for human review; hashed too).
        input_hash: SHA-256 of the input text.
        literal_vector_hash: SHA-256 of the Boolean literal vector.
        model_version_id: ``name@shorthash`` of the trained controller.
        route: Chosen route id (a class index, or -1 for escalate-to-human).
        route_name: Human-readable route label.
        abstained: Whether the margin fell below the escalation threshold.
        margin: Top-minus-runner-up class-score gap.
        firing_clause_ids: Ids of clauses that fired on this input.
        class_scores: Per-class vote totals (route arithmetic).
        cnf_path: Path to the DIMACS CNF replaying the firing pattern.
        signature: HMAC-SHA-256 over all other fields.
    """

    input_text: str
    input_hash: str
    literal_vector_hash: str
    model_version_id: str
    route: int
    route_name: str
    abstained: bool
    margin: float
    firing_clause_ids: tuple[int, ...]
    class_scores: dict
    cnf_path: str
    signature: str = ""

    def fields_for_signing(self) -> dict:
        d = asdict(self)
        d.pop("signature", None)
        return d


def sign(receipt_fields: dict, key: bytes) -> str:
    """HMAC-SHA-256 over canonical JSON of the receipt fields (no signature)."""
    msg = canonical_json(receipt_fields).encode("utf-8")
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def verify_signature(receipt: ClauseReceipt, key: bytes) -> bool:
    """Constant-time comparison of the stored and recomputed signatures."""
    expected = sign(receipt.fields_for_signing(), key)
    return hmac.compare_digest(expected, receipt.signature)


def _resolve_key(key: bytes | None) -> bytes:
    if key is not None:
        return key
    return os.environ.get(_DEFAULT_KEY_ENV, _DEFAULT_KEY).encode("utf-8")


def build_receipt(
    *,
    input_text: str,
    literal_vector: list[int],
    model_version_id: str,
    route: int,
    route_name: str,
    abstained: bool,
    margin: float,
    firing_clauses: list[FiringClause],
    n_classes: int,
    cnf_path: str | Path,
    class_scores: dict | None = None,
    key: bytes | None = None,
) -> ClauseReceipt:
    """Assemble, encode, and sign a receipt for one decision.

    If ``class_scores`` is given (the controller's true per-class vote sums) it
    is recorded as authoritative; otherwise the scores are reconstructed from
    the firing clauses. The CNF always encodes the firing pattern for replay.
    """
    enc = encode_clauses_to_cnf(
        firing_clauses,
        literal_vector,
        label=route,
        n_classes=n_classes,
        write_dimacs_path=cnf_path,
    )
    scores = class_scores if class_scores is not None else enc["class_scores"]
    fields = {
        "input_text": input_text,
        "input_hash": sha256_of(input_text),
        "literal_vector_hash": sha256_of(list(map(int, literal_vector))),
        "model_version_id": model_version_id,
        "route": int(route),
        "route_name": route_name,
        "abstained": bool(abstained),
        "margin": float(margin),
        "firing_clause_ids": tuple(int(fc.clause_id) for fc in firing_clauses),
        "class_scores": {int(k): int(v) for k, v in scores.items()},
        "cnf_path": str(enc["dimacs_path"] or cnf_path),
    }
    key_b = _resolve_key(key)
    signature = sign(fields, key_b)
    return ClauseReceipt(signature=signature, **fields)


def verify_receipt(receipt: ClauseReceipt, *, key: bytes | None = None, re_solve: bool = True) -> dict:
    """Verify a receipt. Returns ``{"signature_ok","sat_ok","details"}``.

    The signature check needs the key. The SAT replay reads the DIMACS file and
    additionally asserts the recorded route is the argmax of the recorded class
    scores; if the file is missing the structural replay is skipped but the
    arithmetic still runs.
    """
    details: dict[str, Any] = {}
    signature_ok = verify_signature(receipt, _resolve_key(key))
    details["signature"] = signature_ok

    sat_ok = True
    # Arithmetic: recorded route must be argmax of recorded class scores.
    scores = receipt.class_scores
    route = receipt.route
    if not receipt.abstained and scores:
        recorded = scores.get(route, scores.get(str(route), 0))
        others = [v for k, v in scores.items() if str(k) != str(route)]
        arithmetic_ok = all(recorded >= o for o in others) if others else True
        details["arithmetic"] = arithmetic_ok
        sat_ok = sat_ok and arithmetic_ok

    if re_solve:
        cnf_file = Path(receipt.cnf_path)
        if cnf_file.exists():
            try:
                from pysat.formula import CNF  # lazy, optional

                formula = CNF(from_file=str(cnf_file))
                res = solve_cnf(formula.clauses, formula.nv)
                details["sat_replay"] = res["sat"]
                details["sat_stats"] = res["stats"]
                sat_ok = sat_ok and res["sat"]
            except ImportError:  # pragma: no cover
                log.warning("python-sat not installed; skipping SAT replay")
                details["sat_replay"] = "skipped"
        else:
            log.warning("CNF file missing at %s; skipping SAT replay", cnf_file)
            details["sat_replay"] = "missing"

    return {"signature_ok": signature_ok, "sat_ok": sat_ok, "details": details}
