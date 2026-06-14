"""The clause-driven control layer that sits in front of an LLM agent.

The controller is the object that actually drives the LLM. Given an input
string it produces a :class:`Decision`: a route (which expert, tool, or system
prompt the agent should use), a confidence margin, an abstain/escalate flag, and
optionally a signed :class:`~cdllm.verify.certificate.ClauseReceipt`. The route
is the argmax of the Tsetlin Machine class scores; the agent then conditions its
behaviour on that route. Because the policy is a clause set, every route is
explained by the exact clauses that fired, and the operator can edit the policy
through :mod:`cdllm.control.policy`.

The controller bundles the three frozen pieces (LLM featuriser, booleniser,
trained Tsetlin Machine) plus the route vocabulary. It is deliberately thin:
all learning lives in the Tsetlin Machine, all auditing in
:mod:`cdllm.verify`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..features.binarize import Booleanizer
from ..features.featurizer import LLMFeaturizer
from ..tm.coalesced import CoalescedTsetlinMachine
from ..verify.certificate import ClauseReceipt, build_receipt
from ..verify.sat_encoder import FiringClause

#: Route id and name used when the controller escalates to a human.
ESCALATE_ROUTE = -1
ESCALATE_NAME = "escalate_to_human"


@dataclass
class Decision:
    """The outcome of one control decision."""

    input_text: str
    route: int
    route_name: str
    margin: float
    abstained: bool
    scores: dict
    firing_clause_ids: list[int] = field(default_factory=list)
    receipt: ClauseReceipt | None = None

    def to_dict(self) -> dict:
        d = {
            "input_text": self.input_text,
            "route": int(self.route),
            "route_name": self.route_name,
            "margin": float(self.margin),
            "abstained": bool(self.abstained),
            "scores": self.scores,
            "firing_clause_ids": list(self.firing_clause_ids),
        }
        if self.receipt is not None:
            from dataclasses import asdict

            d["receipt"] = asdict(self.receipt)
        return d


class ClauseDrivenController:
    """Frozen featuriser + booleniser + trained Tsetlin Machine + route names."""

    def __init__(
        self,
        featurizer: LLMFeaturizer | None,
        booleanizer: Booleanizer,
        tm: CoalescedTsetlinMachine,
        route_names: list[str],
        *,
        escalate_threshold: float = 0.0,
    ) -> None:
        self.featurizer = featurizer
        self.booleanizer = booleanizer
        self.tm = tm
        self.route_names = list(route_names)
        self.escalate_threshold = float(escalate_threshold)

    # -- encoding -----------------------------------------------------------
    def _literals(self, texts: list[str]) -> np.ndarray:
        if self.featurizer is None:
            raise RuntimeError("controller has no featurizer; use decide_from_embeddings")
        emb = self.featurizer.encode(list(texts))
        return self.booleanizer.transform(emb)

    # -- decisions ----------------------------------------------------------
    def decide(
        self,
        text: str,
        *,
        write_receipt: bool = False,
        cnf_dir: str | Path = "results/receipts",
        key: bytes | None = None,
    ) -> Decision:
        """Decide the route for a single input string."""
        literals = self._literals([text])
        return self._decide_from_literals(text, literals[0], write_receipt=write_receipt, cnf_dir=cnf_dir, key=key)[0]

    def decide_batch(self, texts: list[str]) -> list[Decision]:
        """Decide routes for many inputs (no receipts, for evaluation speed)."""
        literals = self._literals(list(texts))
        return self._decide_batch_from_literals(list(texts), literals)

    def decide_from_embeddings(self, texts: list[str], embeddings: np.ndarray) -> list[Decision]:
        """Decide routes given precomputed embeddings (skips the featuriser)."""
        literals = self.booleanizer.transform(np.asarray(embeddings, dtype=np.float32))
        return self._decide_batch_from_literals(list(texts), literals)

    def decide_with_embedding(
        self,
        text: str,
        embedding: np.ndarray,
        *,
        write_receipt: bool = True,
        cnf_dir: str | Path = "results/receipts",
        key: bytes | None = None,
    ) -> Decision:
        """Decide for one input given a precomputed embedding, with a receipt."""
        literal_vec = self.booleanizer.transform(np.asarray(embedding, dtype=np.float32)[None, :])[0]
        return self._decide_from_literals(text, literal_vec, write_receipt=write_receipt, cnf_dir=cnf_dir, key=key)[0]

    # -- internals ----------------------------------------------------------
    def _route_name(self, route: int) -> str:
        if route == ESCALATE_ROUTE:
            return ESCALATE_NAME
        return self.route_names[route] if 0 <= route < len(self.route_names) else str(route)

    def _decide_batch_from_literals(self, texts: list[str], literals: np.ndarray) -> list[Decision]:
        preds, margins, scores = self.tm.predict_with_margin(literals)
        out: list[Decision] = []
        for i, text in enumerate(texts):
            abstained = bool(margins[i] <= self.escalate_threshold)
            route = ESCALATE_ROUTE if abstained else int(preds[i])
            out.append(
                Decision(
                    input_text=text,
                    route=route,
                    route_name=self._route_name(route),
                    margin=float(margins[i]),
                    abstained=abstained,
                    scores={int(c): int(scores[i, c]) for c in range(scores.shape[1])},
                )
            )
        return out

    def _decide_from_literals(
        self,
        text: str,
        literal_vec: np.ndarray,
        *,
        write_receipt: bool,
        cnf_dir: str | Path,
        key: bytes | None,
    ) -> list[Decision]:
        scores = self.tm.class_sums(literal_vec[None, :])[0]
        order = np.argsort(-scores)
        top = int(order[0])
        margin = float(scores[order[0]] - scores[order[1]]) if len(order) > 1 else float(scores[order[0]])
        abstained = bool(margin <= self.escalate_threshold)
        route = ESCALATE_ROUTE if abstained else top
        scores_dict = {int(c): int(scores[c]) for c in range(len(scores))}

        firing = self.tm.firing_clauses(literal_vec.astype(np.float32))
        firing_ids = [fc["clause_id"] for fc in firing]

        receipt = None
        if write_receipt:
            target = top  # certify the argmax route even when escalating
            fcs: list[FiringClause] = []
            for fc in firing:
                w = int(fc["weights"][target])
                if w == 0:
                    continue
                lits = fc["literals"]
                fcs.append(
                    FiringClause(
                        clause_id=int(fc["clause_id"]),
                        route_class=target,
                        polarity=1 if w > 0 else -1,
                        weight=abs(w),
                        positive_literal_ids=tuple(lits["positive"]),
                        negative_literal_ids=tuple(lits["negative"]),
                    )
                )
            cnf_path = Path(cnf_dir) / f"{self.tm.version_id().split('@')[-1]}_{abs(hash(text)) % (10**10)}.cnf"
            receipt = build_receipt(
                input_text=text,
                literal_vector=[int(v) for v in literal_vec],
                model_version_id=self.tm.version_id(),
                route=route if not abstained else ESCALATE_ROUTE,
                route_name=self._route_name(route),
                abstained=abstained,
                margin=margin,
                firing_clauses=fcs,
                n_classes=int(self.tm.n_classes),
                cnf_path=cnf_path,
                class_scores=scores_dict,
                key=key,
            )

        return [
            Decision(
                input_text=text,
                route=route,
                route_name=self._route_name(route),
                margin=margin,
                abstained=abstained,
                scores=scores_dict,
                firing_clause_ids=firing_ids,
                receipt=receipt,
            )
        ]
