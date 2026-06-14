"""Evaluation metrics for clause-driven control.

Mirrors ``clauseguard-llm-graphtm/src/clauseguard/eval/metrics.py`` so that
cross-paper comparisons use identical machinery. ``bootstrap_ci`` in particular
is byte-for-byte the same percentile bootstrap used in graphtm-cbr and
ClauseGuard, so a confidence interval reported here means the same thing it
means there.

The control-specific additions are the selective-prediction metrics:
``risk_coverage_curve`` and ``aurc`` for the abstain/escalate knob, plus
``recall_at_precision`` and ``expected_calibration_error`` for the
out-of-scope (escalate-to-human) head.

Empty input returns ``float("nan")`` rather than raising, so a partially
populated results table never crashes an aggregation script.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def label_accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Top-1 accuracy."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.size == 0:
        return float("nan")
    return float((yt == yp).mean())


def macro_f1(y_true: Sequence[int], y_pred: Sequence[int], n_classes: int | None = None) -> float:
    """Unweighted mean of per-class F1, averaged over classes that occur."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.size == 0:
        return float("nan")
    classes = range(n_classes) if n_classes is not None else sorted(set(yt.tolist()) | set(yp.tolist()))
    f1s: list[float] = []
    for c in classes:
        tp = int(((yp == c) & (yt == c)).sum())
        fp = int(((yp == c) & (yt != c)).sum())
        fn = int(((yp != c) & (yt == c)).sum())
        if tp + fp + fn == 0:
            continue
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * precision * recall / (precision + recall) if (precision + recall) else 0.0)
    return float(np.mean(f1s)) if f1s else float("nan")


def auroc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Area under the ROC curve via the Mann-Whitney U rank-sum identity.

    ``y_true`` is a binary indicator (1 = positive); ``y_score`` is the score
    for the positive class (higher means more positive). Ties are handled with
    average ranks.
    """
    yt = np.asarray(y_true).astype(int)
    ys = np.asarray(y_score, dtype=float)
    n_pos = int((yt == 1).sum())
    n_neg = int((yt == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(ys, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(ys) + 1)
    # Average ranks for ties.
    _, inv, counts = np.unique(ys, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    start = cum - counts
    avg_rank = (start + cum + 1) / 2.0
    ranks = avg_rank[inv]
    rank_sum_pos = ranks[yt == 1].sum()
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap mean plus a ``confidence`` level percentile CI.

    Returns ``(observed_mean, lo, hi)``. The point estimate is the observed
    mean of ``values``; ``lo`` and ``hi`` are the percentile bounds of the
    bootstrap distribution of the mean.
    """
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    boots = np.array([arr[rng.integers(0, n, size=n)].mean() for _ in range(n_resamples)])
    lo = float(np.percentile(boots, (1 - confidence) / 2 * 100))
    hi = float(np.percentile(boots, (1 + confidence) / 2 * 100))
    return float(arr.mean()), lo, hi


def paired_wilcoxon(a: Sequence[float], b: Sequence[float], *, alternative: str = "greater") -> dict:
    """One-sided paired Wilcoxon signed-rank test (scipy imported lazily)."""
    if len(a) != len(b):
        raise ValueError("paired_wilcoxon requires equal-length inputs")
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError("alternative must be two-sided, greater, or less")
    from scipy import stats  # lazy, optional

    res = stats.wilcoxon(np.asarray(a, dtype=float), np.asarray(b, dtype=float), alternative=alternative)
    return {"statistic": float(res.statistic), "pvalue": float(res.pvalue), "alternative": alternative}


def recall_at_precision(y_true: Sequence[int], y_score: Sequence[float], *, min_precision: float = 0.95) -> float:
    """Highest recall achievable at or above ``min_precision`` for the positive class."""
    yt = np.asarray(y_true).astype(int)
    ys = np.asarray(y_score, dtype=float)
    if yt.size == 0 or (yt == 1).sum() == 0:
        return float("nan")
    order = np.argsort(-ys, kind="mergesort")
    yt = yt[order]
    tp = np.cumsum(yt == 1)
    fp = np.cumsum(yt == 0)
    total_pos = int((yt == 1).sum())
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / total_pos
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def risk_coverage_curve(
    correct: Sequence[int], confidence: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Selective-risk vs coverage curve.

    ``correct[i]`` is 1 if prediction ``i`` is correct; ``confidence[i]`` is the
    confidence used to decide whether to answer (higher means answer first).
    Returns ``(coverage, risk)`` arrays where, at each coverage level, the model
    answers the most confident fraction of inputs and ``risk`` is the error rate
    on that answered subset.
    """
    c = np.asarray(correct).astype(int)
    conf = np.asarray(confidence, dtype=float)
    n = len(c)
    if n == 0:
        return np.array([]), np.array([])
    order = np.argsort(-conf, kind="mergesort")
    c = c[order]
    cum_correct = np.cumsum(c)
    k = np.arange(1, n + 1)
    coverage = k / n
    risk = 1.0 - cum_correct / k
    return coverage, risk


def aurc(correct: Sequence[int], confidence: Sequence[float]) -> float:
    """Area under the risk-coverage curve (lower is better)."""
    coverage, risk = risk_coverage_curve(correct, confidence)
    if coverage.size < 2:
        return float("nan")
    # Trapezoidal rule, version-agnostic (np.trapz was removed in numpy 2.x).
    dx = np.diff(coverage)
    return float(np.sum(dx * (risk[:-1] + risk[1:]) / 2.0))


def selective_accuracy_at_coverage(
    correct: Sequence[int], confidence: Sequence[float], *, coverage: float = 0.8
) -> float:
    """Accuracy on the most-confident ``coverage`` fraction of predictions."""
    cov, risk = risk_coverage_curve(correct, confidence)
    if cov.size == 0:
        return float("nan")
    idx = int(np.searchsorted(cov, coverage, side="left"))
    idx = min(idx, len(risk) - 1)
    return float(1.0 - risk[idx])


def expected_calibration_error(
    correct: Sequence[int], confidence: Sequence[float], *, n_bins: int = 10
) -> float:
    """Expected Calibration Error over ``n_bins`` equal-width confidence bins.

    ``confidence`` is assumed normalised to ``[0, 1]``.
    """
    c = np.asarray(correct, dtype=float)
    conf = np.asarray(confidence, dtype=float)
    if c.size == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(c)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if not mask.any():
            continue
        acc = c[mask].mean()
        avg_conf = conf[mask].mean()
        ece += (mask.sum() / n) * abs(acc - avg_conf)
    return float(ece)


def latency_percentiles(latencies_ms: Sequence[float]) -> dict:
    """``{"p50","p95","p99","mean","max"}`` over a list of millisecond timings."""
    arr = np.asarray(latencies_ms, dtype=float)
    if arr.size == 0:
        return {k: float("nan") for k in ("p50", "p95", "p99", "mean", "max")}
    return {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "mean": float(arr.mean()),
        "max": float(arr.max()),
    }
