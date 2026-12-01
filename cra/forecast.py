"""Weekly demand forecasting with rolling-origin backtests.

Series: weekly units for the top products (by revenue among products that sold in at least 90% of
weeks). Weeks run Monday to Sunday; the partial first week (data starts Tue 2009-12-01) and partial
last week (data ends Fri 2011-12-09) are dropped, leaving 104 full weeks. Christmas closure weeks are
real zeros and stay in.

Every model sees only weeks before the forecast origin. MASE is scaled by the in-sample one-step naive
MAE (a 52-week seasonal scale needs two full years of history before the origin, which no origin has).
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

FIRST_WEEK, LAST_WEEK = "2009-12-07", "2011-11-28"
SEASON = 52

WEEKLY_SQL = """
with weeks as (
    select distinct week_start from main.dim_date where week_start between $first and $last
),
sales as (
    select d.week_start, f.stock_code, sum(f.quantity) as units, sum(f.revenue) as revenue
    from main.fct_invoice_lines f join main.dim_date d using (date_key)
    where not f.is_return and d.week_start between $first and $last
    group by all
),
eligible as (
    select stock_code, sum(revenue) as revenue, count(*) as weeks_sold
    from sales group by stock_code
    having count(*) >= $min_share * (select count(*) from weeks)
),
top as (select stock_code from eligible order by revenue desc, stock_code limit $n)
select w.week_start, t.stock_code, coalesce(s.units, 0) as units
from weeks w cross join top t
left join sales s on s.week_start = w.week_start and s.stock_code = t.stock_code
order by t.stock_code, w.week_start
"""


def weekly_panel(con, n_products: int = 20, min_week_share: float = 0.9) -> pd.DataFrame:
    df = con.execute(WEEKLY_SQL, {"first": pd.Timestamp(FIRST_WEEK).date(), "last": pd.Timestamp(LAST_WEEK).date(),
                                  "n": n_products, "min_share": min_week_share}).df()
    wide = df.pivot(index="week_start", columns="stock_code", values="units").astype(float)
    return wide.sort_index()


# ------------------------------------------------------------------ per-series statistical models

def seasonal_naive(y: np.ndarray, h: int) -> np.ndarray:
    n = len(y)
    return np.array([y[n + i - SEASON] if n + i - SEASON >= 0 else y[-1] for i in range(h)], float)


def naive(y: np.ndarray, h: int) -> np.ndarray:
    return np.repeat(float(y[-1]), h)


def ets(y: np.ndarray, h: int) -> np.ndarray:
    """ETS on log1p units, choosing between (A,N,N) and (A,Ad,N) by AIC. No seasonal term: one or two
    seasons of history cannot estimate 52 weekly seasonal states."""
    z = np.log1p(y)
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for trend, damped in ((None, False), ("add", True)):
            try:
                m = ETSModel(z, error="add", trend=trend, damped_trend=damped).fit(disp=False)
            except Exception:  # noqa: BLE001  a failed fit just drops out of the comparison
                continue
            if best is None or m.aic < best.aic:
                best = m
    f = best.forecast(h) if best is not None else np.repeat(z[-1], h)
    return np.clip(np.expm1(np.asarray(f)), 0, None)


ARIMA_ORDERS = [(1, 0, 0), (2, 0, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1), (2, 1, 1)]


def arima(y: np.ndarray, h: int) -> np.ndarray:
    """ARIMA on log1p units, order chosen by AIC from a small grid."""
    z = np.log1p(y)
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for order in ARIMA_ORDERS:
            try:
                m = ARIMA(z, order=order, trend="c" if order[1] == 0 else "n").fit()
            except Exception:  # noqa: BLE001
                continue
            if best is None or m.aic < best.aic:
                best = m
    f = best.forecast(h) if best is not None else np.repeat(z[-1], h)
    return np.clip(np.expm1(np.asarray(f)), 0, None)


# ------------------------------------------------------------------ global LightGBM (direct, multi-horizon)

def _rows(Y: np.ndarray, week_of_year: np.ndarray, origin: int, h: int, with_target: bool):
    """Feature rows for every series at one origin (the last observed week index) and horizon h.
    Targets are divided by the series' trailing 13-week mean so one model serves every product."""
    t = origin + h
    hist = Y[:, : origin + 1]
    scale = hist[:, -13:].mean(axis=1) + 1.0
    lag = lambda k: hist[:, origin - k] / scale  # noqa: E731
    seas = (Y[:, t - SEASON] if t - SEASON >= 0 else hist[:, -1]) / scale
    seas_prev = (Y[:, t - SEASON - 1] if t - SEASON - 1 >= 0 else hist[:, -1]) / scale
    X = np.column_stack([
        lag(0), lag(1), lag(2), lag(3), hist[:, -4:].mean(axis=1) / scale, hist[:, -8:].mean(axis=1) / scale,
        seas, seas_prev, np.full(len(Y), h), np.full(len(Y), week_of_year[t]), np.arange(len(Y)),
    ])
    y = Y[:, t] / scale if with_target else None
    return X, y, scale


GBM_FEATURES = ["lag0", "lag1", "lag2", "lag3", "mean4", "mean8", "seasonal_lag", "seasonal_lag_prev", "horizon",
                "week_of_year", "series"]


def gbm_forecast(Y: np.ndarray, week_of_year: np.ndarray, origin: int, H: int, min_origin: int = 13) -> np.ndarray:
    """Train on every (series, past origin, horizon) whose target week is at or before `origin`,
    then forecast weeks origin+1 .. origin+H for all series. Returns an array (series, H)."""
    Xs, ys = [], []
    for o in range(min_origin, origin):
        for h in range(1, H + 1):
            if o + h > origin:
                break
            X, y, _ = _rows(Y, week_of_year, o, h, True)
            Xs.append(X)
            ys.append(y)
    X, y = np.vstack(Xs), np.concatenate(ys)
    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.9, objective="l1",
                          random_state=0, deterministic=True, force_row_wise=True, n_jobs=4, verbose=-1)
    m.fit(pd.DataFrame(X, columns=GBM_FEATURES), y, categorical_feature=["series"])
    out = np.empty((Y.shape[0], H))
    for h in range(1, H + 1):
        Xh, _, scale = _rows(Y, week_of_year, origin, h, False)
        out[:, h - 1] = np.clip(m.predict(pd.DataFrame(Xh, columns=GBM_FEATURES)), 0, None) * scale
    return out


# ------------------------------------------------------------------ metrics

def wape(actual, pred) -> float:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    return float(np.abs(actual - pred).sum() / np.abs(actual).sum())


def mape(actual, pred) -> float:
    """Over weeks with nonzero actuals only (zero weeks make percentage error undefined)."""
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    nz = actual != 0
    return float(np.mean(np.abs(actual[nz] - pred[nz]) / np.abs(actual[nz])))


def mase_scale(y_train: np.ndarray) -> float:
    return float(np.mean(np.abs(np.diff(y_train)))) or 1.0
