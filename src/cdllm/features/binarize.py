"""Booleanisation of continuous LLM embeddings for the Tsetlin Machine.

A Tsetlin Machine consumes Boolean literals, so the frozen embedding vector has
to be thresholded into bits. We use per-dimension quantile thermometer
encoding: for each embedding dimension we learn ``n_bins - 1`` ascending
thresholds from the training set, then encode a value as the unary "how many
thresholds does it exceed" code. Thermometer encoding keeps the ordering of the
embedding dimension visible to the clauses (the bit ``dim d >= tau`` is itself a
human-readable literal) and is the standard TM booleniser.

The threshold functions mirror
``clauseguard-llm-graphtm/src/clauseguard/graphs/binarize.py`` (strictly
ascending thresholds, uint8 output, deduped percentile cut points); the
stateful :class:`Booleanizer` wraps them with a fit/transform API and records
the per-bit provenance (which embedding dimension and threshold each bit came
from) so a firing literal can be named in a receipt.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def percentile_thresholds(x: np.ndarray, n_bins: int = 5) -> np.ndarray:
    """Ascending, deduplicated percentile thresholds for one feature."""
    qs = np.linspace(0, 100, n_bins + 1)[1:-1]
    th = np.unique(np.percentile(x, qs))
    if len(th) < 1:
        return np.array([np.median(x)])
    return th


def thermometer_encode(x: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """``[v >= t0, v >= t1, ...]`` for ascending ``thresholds``; uint8 output."""
    if thresholds.ndim != 1:
        raise ValueError("thresholds must be 1-D and ascending")
    if len(thresholds) > 1 and not np.all(np.diff(thresholds) > 0):
        raise ValueError("thresholds must be strictly ascending")
    return (x[..., None] >= thresholds[None, :]).astype(np.uint8)


@dataclass
class BitProvenance:
    """Where one Boolean feature came from, for naming literals in a receipt."""

    dim: int
    threshold: float

    def render(self) -> str:
        return f"emb[{self.dim}] >= {self.threshold:.4f}"


class Booleanizer:
    """Quantile thermometer booleniser with per-bit provenance.

    ``fit`` learns thresholds per embedding dimension; ``transform`` produces a
    uint8 matrix ``[n_samples, n_bits]`` where ``n_bits = sum_d len(thresholds_d)``.
    """

    def __init__(self, n_bins: int = 5) -> None:
        self.n_bins = int(n_bins)
        self.thresholds_: list[np.ndarray] = []
        self.provenance_: list[BitProvenance] = []
        self.n_bits_: int = 0

    def fit(self, X: np.ndarray) -> "Booleanizer":
        X = np.asarray(X, dtype=np.float32)
        self.thresholds_ = []
        self.provenance_ = []
        for d in range(X.shape[1]):
            col = X[:, d]
            lo, hi = float(col.min()), float(col.max())
            if hi <= lo:
                # Constant feature: a single threshold above it (never fires).
                th = np.array([lo + 1.0], dtype=np.float32)
            elif np.array_equal(np.unique(col), np.array([lo, hi], dtype=np.float32)) or (
                np.all((col == lo) | (col == hi))
            ):
                # Binary (for example presence features): one threshold at the midpoint.
                th = np.array([(lo + hi) / 2.0], dtype=np.float32)
            else:
                th = percentile_thresholds(col, self.n_bins).astype(np.float32)
            self.thresholds_.append(th)
            for t in th:
                self.provenance_.append(BitProvenance(dim=d, threshold=float(t)))
        self.n_bits_ = len(self.provenance_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        cols = [thermometer_encode(X[:, d], self.thresholds_[d]) for d in range(X.shape[1])]
        return np.concatenate(cols, axis=1).astype(np.uint8)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def name_bit(self, bit_index: int) -> str:
        """Human-readable name of Boolean feature ``bit_index``."""
        if 0 <= bit_index < len(self.provenance_):
            return self.provenance_[bit_index].render()
        return f"bit[{bit_index}]"

    def save(self, path) -> None:
        """Persist thresholds to a ``.npz`` (ragged thresholds flattened)."""
        lengths = np.array([len(t) for t in self.thresholds_], dtype=np.int64)
        flat = np.concatenate(self.thresholds_) if self.thresholds_ else np.array([], dtype=np.float32)
        np.savez(path, n_bins=self.n_bins, lengths=lengths, flat=flat.astype(np.float32))

    @classmethod
    def load(cls, path) -> "Booleanizer":
        d = np.load(path)
        b = cls(n_bins=int(d["n_bins"]))
        lengths = d["lengths"]
        flat = d["flat"]
        b.thresholds_ = []
        b.provenance_ = []
        pos = 0
        for dim, ln in enumerate(lengths):
            th = flat[pos : pos + ln]
            pos += ln
            b.thresholds_.append(th.astype(np.float32))
            for t in th:
                b.provenance_.append(BitProvenance(dim=dim, threshold=float(t)))
        b.n_bits_ = len(b.provenance_)
        return b
