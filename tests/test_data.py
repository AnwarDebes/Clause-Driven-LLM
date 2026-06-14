"""Tests for dataset loaders (skipped if raw files are absent)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cdllm.data import load_banking77, load_clinc150

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.skipif(not (DATA / "clinc150_data_full.json").exists(), reason="CLINC150 not downloaded")
def test_clinc150_shapes():
    ds = load_clinc150(DATA / "clinc150_data_full.json")
    assert ds.n_classes == 150
    assert len(ds.train_texts) == 15000
    assert len(ds.test_texts) == 4500
    assert len(ds.oos["test"]) == 1000
    assert ds.train_labels.min() >= 0 and ds.train_labels.max() == 149


@pytest.mark.skipif(not (DATA / "banking77_train.csv").exists(), reason="Banking77 not downloaded")
def test_banking77_shapes():
    ds = load_banking77(DATA / "banking77_train.csv", DATA / "banking77_test.csv")
    assert ds.n_classes == 77
    assert len(ds.test_texts) == 3080
    # train + val partition the original 10003 training rows
    assert len(ds.train_texts) + len(ds.val_texts) == 10003
    assert set(np.unique(ds.train_labels).tolist()) <= set(range(77))
