"""The CLV library reproduces published parameters, and the SQL summary matches its definitions."""
from __future__ import annotations

import os

import duckdb
import lifetimes
import numpy as np
import pandas as pd
import pytest
from lifetimes import BetaGeoFitter, GammaGammaFitter

from cra import clv

CDNOW = os.path.join(os.path.dirname(lifetimes.__file__), "datasets", "cdnow_customers_summary_with_transactions.csv")


def test_bgnbd_and_gamma_gamma_reproduce_published_cdnow_parameters():
    d = pd.read_csv(CDNOW)
    b = BetaGeoFitter().fit(d["x"], d["t_x"], d["T"])
    # Fader, Hardie and Lee (2005), "Counting your customers the easy way", CDNOW sample
    assert b.params_["r"] == pytest.approx(0.243, abs=1e-3)
    assert b.params_["alpha"] == pytest.approx(4.414, abs=1e-3)
    assert b.params_["a"] == pytest.approx(0.793, abs=1e-3)
    assert b.params_["b"] == pytest.approx(2.426, abs=1e-3)
    r = d[d.x > 0]
    g = GammaGammaFitter().fit(r["x"], r["zbar"])
    # Fader and Hardie (2013), "The Gamma-Gamma model of monetary value": p 6.25, q 3.74, gamma 15.44
    assert g.params_["p"] == pytest.approx(6.25, abs=0.01)
    assert g.params_["q"] == pytest.approx(3.74, abs=0.01)
    assert g.params_["v"] == pytest.approx(15.44, abs=0.01)


def _db(orders):
    con = duckdb.connect()
    o = pd.DataFrame(orders, columns=["customer_id", "date_key", "revenue"])
    o["date_key"] = pd.to_datetime(o.date_key).dt.date
    con.register("o", o)
    con.execute("create table fct_orders as select * from o")
    return con


def test_summary_definitions():
    con = _db([
        (1, "2010-01-01", 10.0), (1, "2010-01-01", 5.0),   # two orders on day 1 = one purchase day
        (1, "2010-01-11", 20.0), (1, "2010-01-21", 40.0),  # two repeat days
        (2, "2010-01-30", 7.0),                            # one-time buyer
        (1, "2010-03-01", 100.0), (2, "2010-02-15", 9.0),  # holdout
        (1, "2011-01-01", 1.0),                            # after the holdout: ignored
    ])
    s = clv.summary(con, "2010-01-31", 60).set_index("customer_id")
    assert s.loc[1, ["frequency", "recency", "T"]].tolist() == [2, 20, 30]
    assert s.loc[1, "monetary_value"] == pytest.approx(30.0)
    assert s.loc[2, ["frequency", "recency", "T"]].tolist() == [0, 0, 1]
    assert s.loc[1, "holdout_purchases"] == 1 and s.loc[1, "holdout_revenue"] == pytest.approx(100.0)
    assert s.loc[2, "holdout_purchases"] == 1


def test_predicted_spend_equals_library_conditional_mean():
    d = pd.read_csv(CDNOW).rename(columns={"x": "frequency", "t_x": "recency", "zbar": "monetary_value"})
    bgf, ggf, pen = clv.fit(d)
    assert pen == 0.0
    p = clv.predict(bgf, ggf, d, 39)
    rep = d.frequency > 0
    lib = ggf.conditional_expected_average_profit(d.frequency[rep], d.monetary_value[rep])
    assert np.allclose(p.pred_spend[rep], lib)
