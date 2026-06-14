"""Human-editable control policy: clause-level recourse for the operator.

Because the control policy is a set of propositional clauses, an operator can
read it and change it by hand. This module gives that editing a small, audited
API and a greedy search that fixes a class of routing errors with a minimal
number of clause edits, the upstream analogue of the counterfactual recourse in
graphtm-cbr and ClauseGuard. There the recourse edits the input (the molecule,
the evidence graph) to flip a verdict; here it edits the policy to fix a route,
which is what "effective human oversight" (EU AI Act Article 14) means when the
human owns the controller rather than the input.

Three edit operations are supported:

* ``suppress_clause``: silence a clause that causes a systematic misroute.
* ``set_weight``: change a clause's vote weight for one class.
* ``add_clause``: insert a hand-authored conjunctive rule (most readable when
  the features are the named lexical tokens of :class:`LexicalFeaturizer`).

``greedy_clause_fix`` searches a bounded candidate set and keeps the single edit
that most improves recall on the targeted class without regressing global
accuracy beyond a tolerance, returning a trace mirroring the lab recourse trace.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .controller import ClauseDrivenController


@dataclass
class PolicyEdit:
    """One edit to the clause policy."""

    op: str  # suppress_clause | set_weight | add_clause
    clause_id: int = -1
    class_id: int = -1
    new_weight: int = 0
    positive_bits: tuple[int, ...] = field(default_factory=tuple)
    negative_bits: tuple[int, ...] = field(default_factory=tuple)
    rationale: str = ""

    def render(self) -> str:
        if self.op == "suppress_clause":
            return f"suppress clause {self.clause_id}"
        if self.op == "set_weight":
            return f"set weight of clause {self.clause_id} for class {self.class_id} to {self.new_weight}"
        if self.op == "add_clause":
            return f"add clause (+{list(self.positive_bits)} -{list(self.negative_bits)}) for class {self.class_id} w={self.new_weight}"
        return self.op


@dataclass
class FixTrace:
    """Result of a greedy clause-fix search."""

    target_class: int
    applied_edits: list[PolicyEdit] = field(default_factory=list)
    recall_before: float = 0.0
    recall_after: float = 0.0
    global_acc_before: float = 0.0
    global_acc_after: float = 0.0
    candidates_tried: int = 0

    def to_dict(self) -> dict:
        return {
            "target_class": int(self.target_class),
            "applied_edits": [e.render() for e in self.applied_edits],
            "recall_before": float(self.recall_before),
            "recall_after": float(self.recall_after),
            "global_acc_before": float(self.global_acc_before),
            "global_acc_after": float(self.global_acc_after),
            "candidates_tried": int(self.candidates_tried),
        }


class PolicyEditor:
    """Apply and evaluate edits to a controller's clause policy in place."""

    def __init__(self, controller: ClauseDrivenController) -> None:
        self.controller = controller
        self.tm = controller.tm

    # -- primitive edits ----------------------------------------------------
    def suppress_clause(self, clause_id: int) -> None:
        self.tm._suppressed[clause_id] = True

    def restore_clause(self, clause_id: int) -> None:
        self.tm._suppressed[clause_id] = False

    def set_weight(self, clause_id: int, class_id: int, new_weight: int) -> None:
        self.tm.weight[clause_id, class_id] = int(new_weight)

    def add_clause(self, positive_bits, negative_bits, class_id: int, weight: int) -> int:
        """Append a hand-authored conjunctive clause; return its new id."""
        n_states = self.tm.config.n_states
        m = 2 * self.tm.n_features
        ta_row = np.ones((1, m), dtype=self.tm.ta.dtype)  # all excluded by default
        for k in positive_bits:
            ta_row[0, int(k)] = 2 * n_states  # include positive literal
        for k in negative_bits:
            ta_row[0, self.tm.n_features + int(k)] = 2 * n_states  # include negated literal
        w_row = np.zeros((1, self.tm.n_classes), dtype=self.tm.weight.dtype)
        w_row[0, class_id] = int(weight)
        self.tm.ta = np.concatenate([self.tm.ta, ta_row], axis=0)
        self.tm.weight = np.concatenate([self.tm.weight, w_row], axis=0)
        self.tm._suppressed = np.concatenate([self.tm._suppressed, np.array([False])])
        self.tm.config.n_clauses = self.tm.ta.shape[0]
        return self.tm.ta.shape[0] - 1

    def apply(self, edit: PolicyEdit) -> None:
        if edit.op == "suppress_clause":
            self.suppress_clause(edit.clause_id)
        elif edit.op == "set_weight":
            self.set_weight(edit.clause_id, edit.class_id, edit.new_weight)
        elif edit.op == "add_clause":
            self.add_clause(edit.positive_bits, edit.negative_bits, edit.class_id, edit.new_weight)
        else:
            raise ValueError(f"unknown edit op: {edit.op}")

    # -- evaluation ---------------------------------------------------------
    def _eval(self, B: np.ndarray, y: np.ndarray) -> tuple[float, dict]:
        pred = self.tm.predict(B)
        acc = float((pred == y).mean())
        return acc, {"pred": pred}

    def class_recall(self, B: np.ndarray, y: np.ndarray, target_class: int) -> float:
        mask = y == target_class
        if not mask.any():
            return float("nan")
        return float((self.tm.predict(B[mask]) == target_class).mean())


def candidate_edits_for_class(
    editor: PolicyEditor, B: np.ndarray, y: np.ndarray, target_class: int, *, max_candidates: int = 20
) -> list[PolicyEdit]:
    """Propose edits likely to improve recall of ``target_class``.

    Two families: (1) suppress clauses that most often fire on misrouted
    target-class items while voting against the target, and (2) reweight the
    clause that votes strongest for the target up by one notch. The candidate
    set is bounded so the search stays sub-second, mirroring the no-BFS rule of
    the lab recourse search.
    """
    tm = editor.tm
    mask = y == target_class
    Bc = B[mask]
    if len(Bc) == 0:
        return []
    pred = tm.predict(Bc)
    wrong = Bc[pred != target_class]
    cands: list[PolicyEdit] = []
    if len(wrong) > 0:
        co = tm._clause_outputs(wrong)  # [n_wrong, n_clauses]
        fire_rate = co.mean(axis=0)  # how often each clause fires on misrouted items
        votes_target = tm.weight[:, target_class]
        # Clauses that fire a lot on misrouted items and vote against the target.
        harm = fire_rate * (votes_target < 0)
        for j in np.argsort(-harm)[: max_candidates // 2]:
            if harm[j] <= 0:
                break
            cands.append(
                PolicyEdit(op="suppress_clause", clause_id=int(j), rationale="fires on misrouted target items, votes against target")
            )
        # Clauses that fire on misrouted items and could be reweighted up for the target.
        promote = fire_rate * (votes_target >= 0)
        for j in np.argsort(-promote)[: max_candidates // 2]:
            if promote[j] <= 0:
                break
            new_w = int(tm.weight[j, target_class]) + max(2, int(abs(tm.weight[:, target_class]).max() // 4) + 1)
            cands.append(
                PolicyEdit(
                    op="set_weight",
                    clause_id=int(j),
                    class_id=int(target_class),
                    new_weight=new_w,
                    rationale="fires on misrouted target items, promote vote for target",
                )
            )
    return cands[:max_candidates]


def greedy_clause_fix(
    controller: ClauseDrivenController,
    B_dev: np.ndarray,
    y_dev: np.ndarray,
    target_class: int,
    *,
    max_edits: int = 1,
    max_candidates: int = 20,
    acc_tolerance: float = 0.002,
) -> FixTrace:
    """Greedily apply up to ``max_edits`` clause edits to raise recall on
    ``target_class`` without dropping global accuracy by more than
    ``acc_tolerance``."""
    editor = PolicyEditor(controller)
    trace = FixTrace(target_class=int(target_class))
    trace.recall_before = editor.class_recall(B_dev, y_dev, target_class)
    trace.global_acc_before = float((controller.tm.predict(B_dev) == y_dev).mean())

    base_recall = trace.recall_before
    base_acc = trace.global_acc_before

    for _ in range(max_edits):
        cands = candidate_edits_for_class(editor, B_dev, y_dev, target_class, max_candidates=max_candidates)
        best = None
        best_gain = 0.0
        saved_state = (controller.tm.ta.copy(), controller.tm.weight.copy(), controller.tm._suppressed.copy(), controller.tm.config.n_clauses)
        for edit in cands:
            trace.candidates_tried += 1
            editor.apply(edit)
            new_recall = editor.class_recall(B_dev, y_dev, target_class)
            new_acc = float((controller.tm.predict(B_dev) == y_dev).mean())
            # restore
            controller.tm.ta, controller.tm.weight, controller.tm._suppressed, controller.tm.config.n_clauses = (
                saved_state[0].copy(),
                saved_state[1].copy(),
                saved_state[2].copy(),
                saved_state[3],
            )
            gain = (new_recall - base_recall)
            if gain > best_gain and new_acc >= base_acc - acc_tolerance:
                best_gain = gain
                best = edit
        if best is None:
            break
        editor.apply(best)
        trace.applied_edits.append(best)
        base_recall = editor.class_recall(B_dev, y_dev, target_class)
        base_acc = float((controller.tm.predict(B_dev) == y_dev).mean())

    trace.recall_after = base_recall
    trace.global_acc_after = base_acc
    return trace
