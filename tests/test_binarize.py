"""Tests for thermometer booleanisation."""

from __future__ import annotations

import numpy as np

from cdllm.features.binarize import Booleanizer, percentile_thresholds, thermometer_encode


def test_thermometer_monotone():
    th = np.array([0.0, 0.5, 1.0])
    enc = thermometer_encode(np.array([-1.0, 0.25, 0.75, 2.0]), th)
    assert enc.dtype == np.uint8
    assert enc.shape == (4, 3)
    # thermometer codes are non-increasing along the threshold axis
    assert np.array_equal(enc[0], [0, 0, 0])
    assert np.array_equal(enc[3], [1, 1, 1])
    for row in enc:
        assert list(row) == sorted(row, reverse=True)


def test_percentile_thresholds_ascending():
    x = np.random.default_rng(0).normal(size=1000)
    th = percentile_thresholds(x, n_bins=5)
    assert np.all(np.diff(th) > 0)


def test_booleanizer_fit_transform_and_provenance():
    X = np.random.default_rng(1).normal(size=(200, 8)).astype(np.float32)
    b = Booleanizer(n_bins=4)
    B = b.fit_transform(X)
    assert B.dtype == np.uint8
    assert B.shape[0] == 200
    assert B.shape[1] == b.n_bits_
    name = b.name_bit(0)
    assert "emb[" in name and ">=" in name


def test_booleanizer_save_load(tmp_path):
    X = np.random.default_rng(2).normal(size=(100, 5)).astype(np.float32)
    b = Booleanizer(n_bins=3).fit(X)
    p = tmp_path / "b.npz"
    b.save(p)
    b2 = Booleanizer.load(p)
    assert np.array_equal(b.transform(X), b2.transform(X))
