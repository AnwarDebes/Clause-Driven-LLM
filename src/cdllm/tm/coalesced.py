"""Coalesced Multi-Class Tsetlin Machine.

A from-scratch, dependency-light implementation of the Coalesced Tsetlin
Machine (Glimsdal and Granmo, 2021, arXiv:2108.07594) with integer-weighted
clauses (Abeyrathna et al., 2020). A single pool of ``n_clauses`` conjunctive
clauses is shared across all classes; each clause carries a signed integer
weight per class, and the sign of that weight is the clause polarity for that
class. The class score is the weighted sum of clause outputs, clipped to
``[-T, T]``.

Why a flat Coalesced TM and not a Graph TM. The sibling projects graphtm-cbr
and ClauseGuard walk molecular and dual claim/evidence graphs, so they need the
Hierarchical Graph TM. Clause-Driven-LLM classifies a single frozen LLM
embedding of one input string, which is a tabular Boolean vector after
binarisation, so the correct and simplest model is a flat weighted TM. Sharing
one clause pool across the 150 CLINC intents (or 77 Banking intents) is what
makes the clause budget tractable for many-class routing.

Design split. Training uses a numba kernel (online, one sample at a time, with
a deterministic per-epoch RNG seed) for speed. Inference, clause inspection, and
receipt generation are pure numpy, so the audit path imports and runs in any
environment, with or without numba.

The clause semantics fixed here are the contract the SAT receipt in
:mod:`cdllm.verify` re-checks: a clause fires on an input iff every literal it
includes is satisfied; an empty clause (no included literal) fires during
training and is silenced during inference.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from ..utils.io import sha256_of

log = logging.getLogger(__name__)

try:  # numba is needed only for training; inference is pure numpy.
    from numba import njit, prange

    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    _HAVE_NUMBA = False
    prange = range  # type: ignore

    def njit(*args, **kwargs):  # type: ignore
        def wrap(fn):
            return fn

        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return wrap


# A per-clause xorshift64* stream gives reproducible feedback independent of the
# thread schedule: clause j only ever draws from its own state, so the result is
# identical for any number of numba threads. ``np.random`` would not give that
# guarantee inside a prange region.
_M64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def _splitmix64_impl(x):
    x = (x + np.uint64(0x9E3779B97F4A7C15)) & _M64
    z = x
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & _M64
    z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & _M64
    z = z ^ (z >> np.uint64(31))
    return z & _M64


def _xorshift_impl(state):
    state ^= (state << np.uint64(13)) & _M64
    state ^= state >> np.uint64(7)
    state ^= (state << np.uint64(17)) & _M64
    return state & _M64


def _u01_impl(state):
    state = _xorshift(state)
    val = (state >> np.uint64(11)) / np.float64(9007199254740992.0)
    return state, val


def _train_minibatch_impl(ta, weight, Xmb, co_mb, p_pos, p_neg, y_true, y_neg, n_states, s, rng_state):
    """Apply Type I and Type II feedback for one minibatch (in place).

    The clause outputs ``co_mb`` ``[batch, n_clauses]`` and the feedback gate
    probabilities ``p_pos`` / ``p_neg`` ``[batch]`` are precomputed in numpy from
    the minibatch-start automaton state, then this kernel parallelises the
    feedback over clauses, with each clause looping over the whole minibatch
    internally. Parallelising over clauses (not over the per-sample launch) is
    what gives the kernel its scaling: one parallel region does ``n_clauses x
    batch x m`` work instead of launching a tiny region per sample.

    ``ta`` is ``[n_clauses, 2*n_features]`` int32 (include iff ``> n_states``);
    ``weight`` is ``[n_clauses, n_classes]`` signed int32. Literal ``k`` maps to
    feature ``x[k]`` for ``k < f`` and to ``1 - x[k - f]`` otherwise. Each clause
    draws from its private RNG stream ``rng_state[j]`` for thread-independent
    reproducibility.
    """
    n_clauses = ta.shape[0]
    f = Xmb.shape[1]
    m = 2 * f
    batch = Xmb.shape[0]
    s_inv = 1.0 / s
    s_rew = (s - 1.0) / s
    two_state = 2 * n_states

    for j in prange(n_clauses):
        st = rng_state[j]
        for i in range(batch):
            cj = co_mb[i, j]
            yt = y_true[i]
            yn = y_neg[i]
            pp = p_pos[i]
            pn = p_neg[i]

            # Feedback from the target class (desired output 1).
            st, u = _u01(st)
            if u <= pp:
                wj = weight[j, yt]
                if wj >= 0:
                    if cj == 1:
                        for k in range(m):
                            if k < f:
                                lit = Xmb[i, k]
                            else:
                                lit = 1 - Xmb[i, k - f]
                            if lit == 1:
                                st, r = _u01(st)
                                if r <= s_rew and ta[j, k] < two_state:
                                    ta[j, k] += 1
                            else:
                                st, r = _u01(st)
                                if r <= s_inv and ta[j, k] > 1:
                                    ta[j, k] -= 1
                        weight[j, yt] = wj + 1
                    else:
                        for k in range(m):
                            st, r = _u01(st)
                            if r <= s_inv and ta[j, k] > 1:
                                ta[j, k] -= 1
                else:
                    if cj == 1:
                        for k in range(m):
                            if ta[j, k] <= n_states:
                                if k < f:
                                    lit = Xmb[i, k]
                                else:
                                    lit = 1 - Xmb[i, k - f]
                                if lit == 0 and ta[j, k] < two_state:
                                    ta[j, k] += 1
                        weight[j, yt] = wj + 1  # drift toward zero

            # Feedback from the sampled negative class (desired output 0).
            st, u = _u01(st)
            if u <= pn:
                wj = weight[j, yn]
                if wj > 0:
                    if cj == 1:
                        for k in range(m):
                            if ta[j, k] <= n_states:
                                if k < f:
                                    lit = Xmb[i, k]
                                else:
                                    lit = 1 - Xmb[i, k - f]
                                if lit == 0 and ta[j, k] < two_state:
                                    ta[j, k] += 1
                        weight[j, yn] = wj - 1  # drift toward zero
                else:
                    if cj == 1:
                        for k in range(m):
                            if k < f:
                                lit = Xmb[i, k]
                            else:
                                lit = 1 - Xmb[i, k - f]
                            if lit == 1:
                                st, r = _u01(st)
                                if r <= s_rew and ta[j, k] < two_state:
                                    ta[j, k] += 1
                            else:
                                st, r = _u01(st)
                                if r <= s_inv and ta[j, k] > 1:
                                    ta[j, k] -= 1
                        weight[j, yn] = wj - 1  # more negative
        rng_state[j] = st


if _HAVE_NUMBA:
    _splitmix64 = njit(cache=True)(_splitmix64_impl)
    _xorshift = njit(cache=True)(_xorshift_impl)
    _u01 = njit(cache=True)(_u01_impl)
    _train_minibatch = njit(parallel=True, cache=True)(_train_minibatch_impl)
else:  # pragma: no cover
    _splitmix64 = _splitmix64_impl
    _xorshift = _xorshift_impl
    _u01 = _u01_impl
    _train_minibatch = _train_minibatch_impl


@dataclass
class TMConfig:
    """Hyperparameters for the Coalesced Tsetlin Machine."""

    n_clauses: int = 800
    T: int = 800
    s: float = 5.0
    n_states: int = 256
    epochs: int = 30
    batch_size: int = 512
    neg_sampling: str = "hardest"  # "hardest" competitor or "random" (canonical)

    def as_dict(self) -> dict:
        return {
            "n_clauses": int(self.n_clauses),
            "T": int(self.T),
            "s": float(self.s),
            "n_states": int(self.n_states),
            "epochs": int(self.epochs),
            "batch_size": int(self.batch_size),
            "neg_sampling": self.neg_sampling,
        }


class CoalescedTsetlinMachine:
    """Weighted, clause-sharing multi-class Tsetlin Machine.

    Parameters mirror :class:`TMConfig`. ``fit`` trains in place; ``predict`` and
    ``class_sums`` are pure numpy. ``clauses`` and ``firing_clauses`` expose the
    learned propositional logic for inspection, receipts, and policy editing.
    """

    def __init__(
        self,
        n_clauses: int = 800,
        T: int = 800,
        s: float = 5.0,
        n_states: int = 256,
        epochs: int = 30,
        seed: int = 42,
        batch_size: int = 512,
        neg_sampling: str = "hardest",
    ) -> None:
        self.config = TMConfig(
            n_clauses=n_clauses,
            T=T,
            s=s,
            n_states=n_states,
            epochs=epochs,
            batch_size=batch_size,
            neg_sampling=neg_sampling,
        )
        self.neg_sampling = neg_sampling
        self.seed = int(seed)
        self.n_features: int | None = None
        self.n_classes: int | None = None
        self.ta: np.ndarray | None = None  # [n_clauses, 2 * n_features] int32
        self.weight: np.ndarray | None = None  # [n_clauses, n_classes] int32
        self._suppressed: np.ndarray | None = None  # bool [n_clauses], policy override

    # -- training -----------------------------------------------------------
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        verbose: bool = False,
        eval_every: int = 1,
        backend: str = "auto",
        device: str = "cuda",
    ) -> "CoalescedTsetlinMachine":
        """Train the machine. Restores the best-validation snapshot if a
        validation set is given.

        ``backend`` is ``"auto"`` (GPU via torch if available, else the numba CPU
        kernel), ``"torch"``, or ``"numba"``. Both backends train the same
        automaton state and clause weights; the GPU path is far faster on
        many-class problems.
        """
        X = np.ascontiguousarray(X, dtype=np.uint8)
        y = np.ascontiguousarray(y, dtype=np.int64)
        n, f = X.shape
        self.n_features = int(f)
        self.n_classes = int(y.max()) + 1
        cfg = self.config

        rng = np.random.default_rng(self.seed)
        # Initialise each TA at the decision boundary (half include, half exclude).
        self.ta = (cfg.n_states + rng.integers(0, 2, size=(cfg.n_clauses, 2 * f))).astype(np.int32)
        # Initialise weights to +1 / -1 (no zeros), giving every clause a polarity.
        self.weight = (2 * rng.integers(0, 2, size=(cfg.n_clauses, self.n_classes)) - 1).astype(np.int32)
        self._suppressed = np.zeros(cfg.n_clauses, dtype=bool)
        self.history_ = []

        # Backend selection.
        chosen = backend
        if backend == "auto":
            from . import torch_backend

            chosen = "torch" if torch_backend.cuda_available() else "numba"
        if chosen == "torch":
            from . import torch_backend

            self.ta, self.weight, self.history_, best = torch_backend.train(
                self.ta,
                self.weight,
                X,
                y,
                n_states=cfg.n_states,
                T=int(cfg.T),
                s=float(cfg.s),
                epochs=cfg.epochs,
                batch_size=cfg.batch_size,
                seed=self.seed,
                neg_sampling=self.neg_sampling,
                device=device,
                X_val=X_val,
                y_val=y_val,
                eval_every=eval_every,
            )
            if best == best:  # not nan
                self.best_val_acc_ = best
            return self

        if not _HAVE_NUMBA:  # pragma: no cover
            log.warning("numba not available; training will be slow (pure Python).")

        # Per-clause RNG streams, seeded deterministically from the model seed.
        rng_state = rng.integers(1, 2**63 - 1, size=cfg.n_clauses, dtype=np.uint64)

        best_acc = -1.0
        best_state: tuple[np.ndarray, np.ndarray] | None = None

        T = int(cfg.T)
        n_classes = self.n_classes
        for epoch in range(cfg.epochs):
            perm = rng.permutation(n)
            for start in range(0, n, cfg.batch_size):
                bidx = perm[start : start + cfg.batch_size]
                Xmb = np.ascontiguousarray(X[bidx])
                ymb = y[bidx]
                b = len(bidx)
                # Clause outputs at minibatch-start state (train rule: empty fires).
                A = (self.ta > cfg.n_states).astype(np.float32)  # [N, 2f]
                Lmb = np.concatenate([Xmb, 1 - Xmb], axis=1).astype(np.float32)  # [b, 2f]
                notfire = A @ (1.0 - Lmb).T  # [N, b]
                co_mb = np.ascontiguousarray((notfire == 0.0).T.astype(np.uint8))  # [b, N]
                S = co_mb.astype(np.int32) @ self.weight  # [b, C]
                # Negative class per sample. The "hardest" mode targets the
                # highest-scoring competitor (a margin-style update that is far
                # stronger than random sampling when there are many classes); the
                # "random" mode is the canonical single-negative TM update.
                if self.neg_sampling == "hardest" and n_classes > 1:
                    masked = S.copy()
                    masked[np.arange(b), ymb] = np.iinfo(masked.dtype).min
                    y_neg = masked.argmax(axis=1)
                else:
                    y_neg = rng.integers(0, n_classes, size=b)
                    clash = y_neg == ymb
                    while clash.any():
                        y_neg[clash] = rng.integers(0, n_classes, size=int(clash.sum()))
                        clash = y_neg == ymb
                s_pos = np.clip(S[np.arange(b), ymb], -T, T).astype(np.float64)
                s_neg = np.clip(S[np.arange(b), y_neg], -T, T).astype(np.float64)
                p_pos = (T - s_pos) / (2.0 * T)
                p_neg = (T + s_neg) / (2.0 * T)
                _train_minibatch(
                    self.ta,
                    self.weight,
                    Xmb,
                    co_mb,
                    p_pos,
                    p_neg,
                    ymb.astype(np.int64),
                    y_neg.astype(np.int64),
                    int(cfg.n_states),
                    float(cfg.s),
                    rng_state,
                )
            if X_val is not None and y_val is not None and (epoch % eval_every == 0 or epoch == cfg.epochs - 1):
                acc = float((self.predict(X_val) == np.asarray(y_val)).mean())
                self.history_.append({"epoch": epoch, "val_acc": acc})
                if verbose:
                    log.info("epoch %d val_acc %.4f", epoch, acc)
                if acc > best_acc:
                    best_acc = acc
                    best_state = (self.ta.copy(), self.weight.copy())

        if best_state is not None:
            self.ta, self.weight = best_state
            self.best_val_acc_ = best_acc
        return self

    # -- inference ----------------------------------------------------------
    def _clause_outputs(self, X: np.ndarray) -> np.ndarray:
        """Boolean clause-output matrix ``[n_samples, n_clauses]`` (inference rule:
        an empty clause is silenced)."""
        X = np.asarray(X, dtype=np.float32)
        f = self.n_features
        L = np.concatenate([X, 1.0 - X], axis=1)  # [B, 2f]
        A = (self.ta > self.config.n_states).astype(np.float32)  # [N, 2f]
        include_count = A.sum(axis=1)  # [N]
        # notfire[j, b] counts included literals that are 0 in sample b.
        notfire = A @ (1.0 - L).T  # [N, B]
        co = (notfire == 0.0) & (include_count[:, None] > 0)
        if self._suppressed is not None and self._suppressed.any():
            co = co & (~self._suppressed[:, None])
        return co.T  # [B, N]

    def class_sums(self, X: np.ndarray) -> np.ndarray:
        """Per-class score matrix ``[n_samples, n_classes]`` (unclipped)."""
        co = self._clause_outputs(X).astype(np.int32)
        return co @ self.weight

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Argmax class for each row of ``X``."""
        return np.argmax(self.class_sums(X), axis=1)

    def predict_with_margin(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(pred, margin, scores)``.

        ``margin`` is the gap between the top and runner-up class scores, the
        natural interpretable confidence used for the abstain/escalate knob.
        """
        scores = self.class_sums(X)
        order = np.argsort(-scores, axis=1)
        pred = order[:, 0]
        top = scores[np.arange(len(scores)), order[:, 0]]
        runner = scores[np.arange(len(scores)), order[:, 1]] if scores.shape[1] > 1 else np.zeros(len(scores))
        return pred, (top - runner), scores

    # -- inspection ---------------------------------------------------------
    def clause_literals(self, clause_id: int) -> dict:
        """Included literals of one clause as ``{"positive": [...], "negative": [...]}``
        feature indices."""
        f = self.n_features
        inc = np.where(self.ta[clause_id] > self.config.n_states)[0]
        pos = [int(k) for k in inc if k < f]
        neg = [int(k - f) for k in inc if k >= f]
        return {"positive": pos, "negative": neg}

    def firing_clauses(self, x: np.ndarray) -> list[dict]:
        """For a single input ``x`` (1-D feature vector), the clauses that fire,
        each with its per-class weight vector and included literals."""
        co = self._clause_outputs(x[None, :])[0]
        out: list[dict] = []
        for j in np.where(co)[0]:
            j = int(j)
            out.append(
                {
                    "clause_id": j,
                    "weights": self.weight[j].tolist(),
                    "literals": self.clause_literals(j),
                }
            )
        return out

    def clause_stats(self) -> dict:
        """Summary statistics over the learned clause set."""
        A = self.ta > self.config.n_states
        lits = A.sum(axis=1)
        nonempty = int((lits > 0).sum())
        return {
            "n_clauses": int(self.config.n_clauses),
            "non_empty_clauses": nonempty,
            "mean_literals": float(lits.mean()),
            "median_literals": float(np.median(lits)),
            "max_literals": int(lits.max()),
        }

    # -- versioning ---------------------------------------------------------
    def version_id(self) -> str:
        """Stable ``name@shorthash`` id of the trained model, used in receipts."""
        meta = {
            "config": self.config.as_dict(),
            "n_features": self.n_features,
            "n_classes": self.n_classes,
            "ta_hash": sha256_of(self.ta) if self.ta is not None else None,
            "weight_hash": sha256_of(self.weight) if self.weight is not None else None,
        }
        return f"cdllm-tm-v0.1.0@{sha256_of(meta)[:12]}"

    # -- persistence --------------------------------------------------------
    def save(self, path) -> None:
        """Save the trained state to a ``.npz`` file."""
        np.savez_compressed(
            path,
            ta=self.ta,
            weight=self.weight,
            suppressed=self._suppressed,
            n_features=self.n_features,
            n_classes=self.n_classes,
            seed=self.seed,
            **{f"cfg_{k}": v for k, v in self.config.as_dict().items()},
        )

    @classmethod
    def load(cls, path) -> "CoalescedTsetlinMachine":
        """Load a machine saved with :meth:`save`."""
        d = np.load(path, allow_pickle=False)
        m = cls(
            n_clauses=int(d["cfg_n_clauses"]),
            T=int(d["cfg_T"]),
            s=float(d["cfg_s"]),
            n_states=int(d["cfg_n_states"]),
            epochs=int(d["cfg_epochs"]),
            seed=int(d["seed"]),
        )
        m.ta = d["ta"]
        m.weight = d["weight"]
        m._suppressed = d["suppressed"]
        m.n_features = int(d["n_features"])
        m.n_classes = int(d["n_classes"])
        return m
