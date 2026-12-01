"""The churn features must not see anything on or after the cutoff; the label must see only the
90 days from the cutoff."""
from __future__ import annotations

import duckdb
import pandas as pd
import pytest

from cra import churn


def make_db(extra_orders=()):
    con = duckdb.connect()
    orders = [  # customer, invoice, date, revenue
        (1, "a1", "2011-01-10", 100.0), (1, "a2", "2011-05-20", 50.0),
        (2, "b1", "2010-11-01", 80.0),
        (3, "c1", "2010-01-01", 10.0),  # outside the 365-day window: not in the population
        *extra_orders,
    ]
    o = pd.DataFrame(orders, columns=["customer_id", "invoice", "date_key", "revenue"])
    o["date_key"] = pd.to_datetime(o.date_key).dt.date
    o["units"], o["n_lines"] = 1, 1
    con.register("o_df", o)
    con.execute("create schema main_x; create table fct_orders as select * from o_df")
    con.execute("""create table fct_invoice_lines as select customer_id, date_key, revenue, false as is_return,
                   'S' || invoice as stock_code from o_df""")
    con.execute("""create table dim_customer as select * from (values (1, 'United Kingdom'), (2, 'France'),
                   (3, 'United Kingdom')) t(customer_id, country)""")
    return con


def test_population_label_and_no_leakage():
    base = churn.features_at(make_db(), "2011-06-01").set_index("customer_id")
    assert sorted(base.index) == [1, 2]
    assert base.loc[1, "recency_days"] == 12 and base.loc[1, "orders_365"] == 2
    assert base.loc[1, "churned"] == 1 and base.loc[2, "churned"] == 1
    # orders on the cutoff day and inside the label window change the label, never a feature;
    # an order after the label window changes nothing
    later = churn.features_at(make_db([(1, "a3", "2011-06-01", 999.0), (2, "b2", "2011-08-29", 5.0),
                                       (2, "b3", "2011-08-30", 5.0)]), "2011-06-01").set_index("customer_id")
    feats = [c for c in churn.FEATURES]
    pd.testing.assert_frame_equal(base[feats], later[feats])
    assert later.loc[1, "churned"] == 0 and later.loc[2, "churned"] == 0
    after = churn.features_at(make_db([(2, "b4", "2011-08-31", 5.0)]), "2011-06-01").set_index("customer_id")
    assert after.loc[2, "churned"] == 1  # 2011-08-31 is day 91


def test_training_cutoffs_have_closed_labels():
    cs = ["2010-06-01", "2010-09-01", "2010-12-01", "2011-03-01"]
    assert churn.train_cutoffs_for("2010-12-01", cs) == ["2010-06-01", "2010-09-01"]
    assert churn.train_cutoffs_for("2010-09-01", cs) == ["2010-06-01"]
    assert churn.train_cutoffs_for("2010-08-29", cs) == []


@pytest.mark.parametrize("model", [churn.logistic_model, churn.gbm_model])
def test_models_fit_and_are_deterministic(model):
    import numpy as np
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, len(churn.FEATURES))), columns=churn.FEATURES)
    y = (X.recency_days + rng.normal(size=400) > 0).astype(int)
    p1 = model().fit(X, y).predict_proba(X)[:, 1]
    p2 = model().fit(X, y).predict_proba(X)[:, 1]
    assert (p1 == p2).all()
