import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from cra import metrics


def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = np.round(rng.normal(size=500) + y, 1)  # rounding creates ties
    assert metrics.auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_bootstrap_is_paired_and_brackets_the_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    a = y + rng.normal(scale=0.5, size=400)
    out = metrics.bootstrap_ci(y, {"a": a, "same": a.copy()}, metrics.auc, n_boot=200)
    m = out["metrics"]["a"]
    assert m["lo"] <= m["est"] <= m["hi"]
    d = out["diffs"]["a - same"]
    assert d["est"] == 0 and d["lo"] == 0 and d["hi"] == 0  # identical scores on the same resamples


def test_capture_at():
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 0])
    s = np.array([9, 8, 7, 1, 6, 2, 3, 4, 5, 0])
    c = metrics.capture_at(y, s, 3, value=np.arange(10))
    assert c["precision"] == pytest.approx(2 / 3)
    assert c["capture"] == pytest.approx(2 / 3)
    assert c["lift"] == pytest.approx((2 / 3) / 0.3)
    assert c["value_capture"] == pytest.approx((0 + 1) / (0 + 1 + 4))


def test_reliability_perfect_calibration():
    p = np.repeat([0.1, 0.5, 0.9], 1000)
    y = np.concatenate([np.r_[np.ones(100), np.zeros(900)], np.r_[np.ones(500), np.zeros(500)],
                        np.r_[np.ones(900), np.zeros(100)]])
    _, ece = metrics.reliability(y, p, bins=3)
    assert ece == pytest.approx(0.0, abs=1e-12)
