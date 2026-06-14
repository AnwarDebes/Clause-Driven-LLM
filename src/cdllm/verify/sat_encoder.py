"""Encode a clause-driven routing decision as a SAT-checkable certificate.

For every decision the controller can emit a DIMACS CNF whose satisfying
assignment is exactly the recorded literal vector, with one auxiliary "fire"
variable per firing clause tied biconditionally to its literals. An auditor can
then (a) confirm the firing pattern is consistent with the recorded input by a
SAT solve, and (b) re-add the class-vote arithmetic to confirm the recorded
route is the argmax. The vote arithmetic is kept as metadata rather than
pseudo-Booleanised into CNF, exactly as in
``clauseguard-llm-graphtm/src/clauseguard/verify/sat_encoder.py``; the SAT part
certifies the firing pattern, the arithmetic certifies the route.

If ``python-sat`` is installed the DIMACS file is written and Glucose 4 can
replay it; if not, the encode path degrades gracefully (warn and skip the file)
and the arithmetic certificate still stands on its own.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FiringClause:
    """One clause that fired on the audited input.

    Attributes:
        clause_id: Index of the clause in the shared pool.
        route_class: Class id this record's weight is reported against.
        polarity: ``+1`` if the clause votes for ``route_class``, ``-1`` against.
        weight: Absolute integer vote weight contributed to ``route_class``.
        positive_literal_ids: Boolean-feature indices the clause includes plain.
        negative_literal_ids: Boolean-feature indices the clause includes negated.
    """

    clause_id: int
    route_class: int
    polarity: int
    weight: int
    positive_literal_ids: tuple[int, ...] = field(default_factory=tuple)
    negative_literal_ids: tuple[int, ...] = field(default_factory=tuple)


def _vote_arithmetic(clauses: Sequence[FiringClause], n_classes: int) -> dict[int, int]:
    scores = {c: 0 for c in range(n_classes)}
    for fc in clauses:
        scores[fc.route_class] = scores.get(fc.route_class, 0) + int(fc.polarity) * int(fc.weight)
    return scores


def encode_clauses_to_cnf(
    clauses: Sequence[FiringClause],
    literal_vector: Sequence[int],
    label: int,
    n_classes: int,
    *,
    write_dimacs_path: str | Path | None = None,
) -> dict:
    """Encode the firing pattern to CNF.

    Returns ``{"cnf_clauses", "num_vars", "dimacs_path", "class_scores",
    "recorded_label", "auditor_assertion"}``. Variables are 1-indexed: Boolean
    feature ``i`` maps to DIMACS variable ``i + 1``; a fresh variable per firing
    clause encodes "this clause fired".
    """
    n_literals = len(literal_vector)
    cnf: list[list[int]] = []

    # Unit clauses pin every Boolean feature to its recorded value.
    for i, v in enumerate(literal_vector):
        var = i + 1
        cnf.append([var] if int(v) else [-var])

    # One fire variable per clause, tied biconditionally to its literals.
    next_var = n_literals + 1
    for fc in clauses:
        fire = next_var
        next_var += 1
        for li in fc.positive_literal_ids:
            cnf.append([-fire, li + 1])  # fire -> feature li is 1
        for li in fc.negative_literal_ids:
            cnf.append([-fire, -(li + 1)])  # fire -> feature li is 0
        back = [fire]
        back += [-(li + 1) for li in fc.positive_literal_ids]
        back += [(li + 1) for li in fc.negative_literal_ids]
        cnf.append(back)  # all literals satisfied -> fire

    scores = _vote_arithmetic(clauses, n_classes)
    dimacs_path: str | None = None
    if write_dimacs_path is not None:
        try:
            from pysat.formula import CNF  # lazy, optional

            p = Path(write_dimacs_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            CNF(from_clauses=cnf).to_file(str(p))
            dimacs_path = str(p)
        except ImportError:  # pragma: no cover
            log.warning("python-sat not installed; skipping DIMACS write to %s", write_dimacs_path)

    return {
        "cnf_clauses": cnf,
        "num_vars": next_var - 1,
        "dimacs_path": dimacs_path,
        "class_scores": scores,
        "recorded_label": int(label),
        "auditor_assertion": "score(recorded_label) >= max(score(other_classes))",
    }


def solve_cnf(cnf_clauses: Sequence[Sequence[int]], num_vars: int) -> dict:
    """Run Glucose 4 over the CNF. Returns ``{"sat","model","stats"}``.

    Raises ``ImportError`` if ``python-sat`` is unavailable (the encode path
    degrades gracefully, but an explicit solve requires the solver).
    """
    try:
        from pysat.solvers import Glucose4  # lazy, optional
    except ImportError as exc:  # pragma: no cover
        raise ImportError("python-sat is required for SAT solving. Install via `pip install python-sat`.") from exc

    with Glucose4(bootstrap_with=[list(c) for c in cnf_clauses]) as solver:
        sat = bool(solver.solve())
        model = solver.get_model() if sat else None
        stats = {}
        if hasattr(solver, "accum_stats"):
            raw = solver.accum_stats()
            for k in ("decisions", "propagations", "conflicts", "restarts"):
                if k in raw:
                    stats[k] = int(raw[k])
    stats["num_vars"] = int(num_vars)
    stats["num_clauses"] = len(cnf_clauses)
    return {"sat": sat, "model": model, "stats": stats}
