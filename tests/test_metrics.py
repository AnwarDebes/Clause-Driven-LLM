"""Tests for evaluation metrics, especially the bootstrap CI contract."""

from __future__ import annotations

import numpy as np

from cdllm.eval.metrics import (
    aurc,
    auroc,
    bootstrap_ci,
    expected_calibration_error,
    label_accuracy,
    macro_f1,
    recall_at_precision,
    risk_coverage_curve,
)


def test_accuracy_and_macro_f1():
    yt = np.array([0, 1, 2, 0, 1, 2])
    yp = np.array([0, 1, 2, 0, 2, 2])
    assert abs(label_accuracy(yt, yp) - 5 / 6) < 1e-9
    assert 0.0 <= macro_f1(yt, yp, n_classes=3) <= 1.0


def test_auroc_perfect_and_chance():
    y = np.array([0, 0, 1, 1])
    assert auroc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert abs(auroc(y, np.array([0.5, 0.5, 0.5, 0.5])) - 0.5) < 1e-9


def test_bootstrap_ci_contract():
    vals = [0.80, 0.82, 0.78, 0.81, 0.79]
    mean, lo, hi = bootstrap_ci(vals, n_resamples=1000, confidence=0.95, seed=42)
    assert abs(mean - np.mean(vals)) < 1e-12  # point estimate is the observed mean
    assert lo <= mean <= hi
    # deterministic under the same seed
    assert bootstrap_ci(vals, seed=42) == bootstrap_ci(vals, seed=42)


def test_bootstrap_ci_empty():
    mean, lo, hi = bootstrap_ci([])
    assert mean != mean and lo != lo and hi != hi  # all nan


def test_risk_coverage_monotone_confidence():
    correct = np.array([1, 1, 0, 1, 0, 0])
    conf = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    cov, risk = risk_coverage_curve(correct, conf)
    assert cov[0] < cov[-1]
    assert cov[-1] == 1.0
    assert 0.0 <= aurc(correct, conf) <= 1.0


def test_recall_at_precision():
    y = np.array([0, 0, 1, 1, 1])
    score = np.array([0.1, 0.2, 0.95, 0.9, 0.3])
    r = recall_at_precision(y, score, min_precision=1.0)
    assert 0.0 <= r <= 1.0


def test_ece_range():
    correct = np.array([1, 0, 1, 1, 0])
    conf = np.array([0.9, 0.4, 0.8, 0.7, 0.3])
    assert 0.0 <= expected_calibration_error(correct, conf, n_bins=5) <= 1.0
