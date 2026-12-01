import math

import numpy as np
import pytest
from scipy.stats import norm

from cra import hypothesis as H
from cra import segments


def test_two_proportions():
    r = H.two_proportions(30, 100, 20, 100)
    assert r["diff"] == pytest.approx(0.10)
    pooled = 0.25
    z = 0.10 / math.sqrt(pooled * (1 - pooled) * (2 / 100))
    assert r["z"] == pytest.approx(z)
    assert r["lo"] < 0.10 < r["hi"]


def test_sample_size_matches_closed_form():
    p0, lift = 0.35, 0.05
    h = 2 * math.asin(math.sqrt(p0 + lift)) - 2 * math.asin(math.sqrt(p0))
    expected = math.ceil(2 * ((norm.ppf(0.975) + norm.ppf(0.8)) / h) ** 2)
    assert abs(H.n_per_arm(p0, lift) - expected) <= 1
    # the minimum detectable lift at that n is the lift we asked for
    assert H.min_detectable_lift(p0, H.n_per_arm(p0, lift)) == pytest.approx(lift, abs=2e-3)


def test_log_ratio_welch_recovers_ratio():
    rng = np.random.default_rng(0)
    a = np.exp(rng.normal(np.log(110), 0.5, 4000))
    b = np.exp(rng.normal(np.log(100), 0.5, 4000))
    r = H.log_ratio_welch(a, b)
    assert r["lo"] < 1.10 < r["hi"]


def test_kmeans_k_choice_on_separated_blobs():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(c, 0.2, (100, 3)) for c in (0, 3, 6)])
    ks = segments.choose_k(x, ks=range(2, 6))
    assert int(ks.loc[ks.silhouette.idxmax(), "k"]) == 3


def test_segment_names():
    assert segments.name_segment(16, 13, 1.0) == "high-value active frequent"
    assert segments.name_segment(400, 1, 0.25) == "lapsed one-or-two-order"
