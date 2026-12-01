import numpy as np
import pytest

from cra import forecast as F


def test_seasonal_naive_and_naive():
    y = np.arange(60, dtype=float)
    assert F.seasonal_naive(y, 3).tolist() == [8.0, 9.0, 10.0]
    assert F.naive(y, 2).tolist() == [59.0, 59.0]


def test_error_metrics():
    a, p = np.array([10.0, 0.0, 5.0]), np.array([8.0, 1.0, 5.0])
    assert F.wape(a, p) == pytest.approx(3 / 15)
    assert F.mape(a, p) == pytest.approx(0.1)  # the zero week is skipped
    assert F.mase_scale(np.array([1.0, 3.0, 2.0])) == pytest.approx(1.5)


def test_statistical_models_return_nonnegative_horizon():
    rng = np.random.default_rng(0)
    y = np.clip(rng.poisson(20, 70).astype(float), 0, None)
    for fn in (F.ets, F.arima):
        f = fn(y, 4)
        assert f.shape == (4,) and (f >= 0).all() and np.isfinite(f).all()


def test_gbm_never_reads_past_the_origin():
    rng = np.random.default_rng(1)
    Y = rng.poisson(30, size=(4, 80)).astype(float)
    woy = np.arange(80) % 52 + 1
    origin = 60
    a = F.gbm_forecast(Y, woy, origin, 4)
    Y2 = Y.copy()
    Y2[:, origin + 1:] = 1e6  # poison everything after the origin
    b = F.gbm_forecast(Y2, woy, origin, 4)
    assert np.array_equal(a, b)
