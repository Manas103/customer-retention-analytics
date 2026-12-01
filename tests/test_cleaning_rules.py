"""Every cleaning rule on hand-made rows: build the real dbt project on a tiny raw table and check
the status each row gets, then that the marts and data tests hold."""
from __future__ import annotations

import duckdb
import pandas as pd
import pytest

from cra import warehouse

S1, S2 = "Year 2009-2010", "Year 2010-2011"
ROWS = [
    # sheet, row, invoice, stock, description, qty, price, ts, customer, country, expected status
    (S1, 2, "100001", "10001", "MUG", 2, 1.00, "2010-01-05 10:00", 1, "United Kingdom", "sale"),
    (S1, 3, "100001", "10001", "MUG", 2, 1.00, "2010-01-05 10:00", 1, "United Kingdom", "exact_duplicate"),
    (S1, 4, "100002", "10002", "JAR", 5, 2.00, "2010-01-06 10:00", 1, "United Kingdom", "reversed_sale"),
    (S1, 5, "C100003", "10002", "JAR", -5, 2.00, "2010-01-06 10:20", 1, "United Kingdom", "reversal"),
    (S1, 6, "C100004", "10001", "MUG", -1, 1.00, "2010-01-08 10:00", 1, "United Kingdom", "return"),
    (S1, 7, "100005", "POST", "POSTAGE", 1, 18.00, "2010-01-09 10:00", 2, "France", "non_product"),
    (S1, 8, "A100006", "B", "Adjust bad debt", 1, -500.0, "2010-01-10 10:00", None, "United Kingdom",
     "bad_debt_adjustment"),
    (S1, 9, "100007", "10003", None, -3, 0.0, "2010-01-11 10:00", None, "United Kingdom", "stock_adjustment"),
    (S1, 10, "100008", "10003", "BAG", 4, 0.0, "2010-01-12 10:00", 2, "France", "zero_price"),
    (S1, 11, "100009", "10003", "BAG", 1, 1.00, "2010-02-01 10:00", 2, "France", "sale"),
    (S1, 12, "100010", "10003", "BAG", 1, 1.00, "2010-02-02 10:00", 3, "United Kingdom", "sale"),
    (S1, 13, "100011", "10003", "BAG", 1, 50.00, "2010-02-03 10:00", 3, "United Kingdom", "price_error"),
    (S1, 14, "100012", "gift_0001_20", "VOUCHER", 1, 20.0, "2010-02-04 10:00", None, "United Kingdom",
     "non_product"),
    (S1, 15, "100013", "10001", "MUG", 3, 1.00, "2010-02-05 10:00", None, "United Kingdom", "sale"),
    (S1, 16, "100014", "10001", "MUG", 6, 1.00, "2010-12-02 09:00", 3, "United Kingdom", "overlap_duplicate"),
    (S2, 2, "100014", "10001", "MUG", 6, 1.00, "2010-12-02 09:00", 3, "United Kingdom", "sale"),
    (S2, 3, "C100015", "10002", "JAR", -5, 2.00, "2010-12-03 09:00", 1, "United Kingdom", "return"),
]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("wh")
    df = pd.DataFrame(ROWS, columns=["source_sheet", "source_row", "Invoice", "StockCode", "Description", "Quantity",
                                     "Price", "InvoiceDate", "CustomerID", "Country", "expected"])
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["CustomerID"] = df["CustomerID"].astype("Int64")
    pq = d / "raw.parquet"
    df.drop(columns="expected").to_parquet(pq, index=False)
    db = d / "wh.duckdb"
    warehouse.load_raw(pq, db)
    rc = warehouse.dbt("build", "--quiet", db=db)
    return db, df, rc


def test_dbt_build_and_data_tests_pass(built):
    assert built[2] == 0


def test_every_row_gets_the_expected_status(built):
    db, df, _ = built
    with duckdb.connect(str(db), read_only=True) as con:
        got = con.sql("select source_sheet, source_row, line_status from staging.int_lines_classified").df()
    m = df.merge(got, on=["source_sheet", "source_row"])
    assert len(m) == len(df)
    bad = m[m.expected != m.line_status][["source_sheet", "source_row", "Invoice", "expected", "line_status"]]
    assert bad.empty, bad.to_string()


def test_marts(built):
    db, _, _ = built
    with duckdb.connect(str(db), read_only=True) as con:
        rev = con.execute("select sum(revenue)::double from main.fct_invoice_lines").fetchone()[0]
        # sales 2 + 1 + 1 + 3 + 6 = 13; returns -1 and -10 (the later JAR cancellation found no sale left)
        assert rev == pytest.approx(13 - 1 - 10)
        c1 = con.execute("select n_orders, net_revenue::double from main.dim_customer where customer_id = 1").fetchone()
        assert c1 == (1, pytest.approx(2 - 1 - 10))  # the reversed JAR order is not an order
        assert con.execute("select count(*) from main.fct_orders where customer_id is null").fetchone()[0] == 0
