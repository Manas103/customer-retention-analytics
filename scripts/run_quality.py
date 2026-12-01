"""Data quality findings with counts: what each cleaning rule took out of the raw file, and why.

All counts are deterministic for a given input file."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cra import paths  # noqa: E402
from cra.report import Report  # noqa: E402
from cra.warehouse import connect  # noqa: E402


def main() -> None:
    r = Report("data_quality")
    con = connect()
    q = lambda s: con.sql(s).df()  # noqa: E731

    r.section("raw file")
    raw = q("select source_sheet, count(*) n, min(InvoiceDate) first_ts, max(InvoiceDate) last_ts "
            "from raw.transactions group by 1 order by 1")
    r.table(raw)
    n_raw = int(raw.n.sum())
    r.line(f"raw rows: {n_raw:,}")
    r.data["raw_rows"] = n_raw

    r.section("rows by status (int_lines_classified), most rows first")
    st = q("select line_status, n_rows, n_rows_no_customer, value from analytics.dq_line_status order by n_rows desc, line_status")
    st["share_of_raw"] = st.n_rows / n_raw
    r.table(st, "{:,.4f}")
    r.data["status"] = {row.line_status: {"rows": int(row.n_rows), "value": float(row.value)}
                        for row in st.itertuples()}

    ov = int(st.set_index("line_status").n_rows.get("overlap_duplicate", 0))
    r.line(f"sheet overlap rows dropped (Dec 1-9 2010 present in both sheets): {ov:,}")

    r.section("missing customer id (in the cleaned fact)")
    m = q("select count(*) n, count(*) filter (where customer_id is null) n_null, "
          "sum(revenue) rev, sum(revenue) filter (where customer_id is null) rev_null from main.fct_invoice_lines").iloc[0]
    r.line(f"fact lines: {int(m.n):,}; without customer id: {int(m.n_null):,} ({m.n_null / m.n:.1%})")
    r.line(f"fact revenue: {m.rev:,.2f}; from lines without customer id: {m.rev_null:,.2f} ({m.rev_null / m.rev:.1%})")
    r.line("guest lines stay in the fact for product demand and are excluded from every customer analysis")
    r.data["fact_lines"] = int(m.n)
    r.data["fact_lines_no_customer"] = int(m.n_null)
    r.data["fact_revenue"] = float(m.rev)
    r.data["guest_revenue_share"] = float(m.rev_null / m.rev)

    r.section("cancellations")
    c = q("select count(*) filter (where line_status='reversal') reversal, count(*) filter (where line_status='return') ret, "
          "count(*) filter (where is_cancellation) all_c from staging.int_lines_classified where line_status <> 'overlap_duplicate'").iloc[0]
    r.line(f"cancellation lines (invoice prefix C, after de-duplication): {int(c.all_c):,}")
    r.line(f"matched to an identical earlier sale and removed with it: {int(c.reversal):,} pairs")
    r.line(f"kept as returns (partial, or no matching sale in the data): {int(c.ret):,}")

    r.section("largest quantities and how they were handled")
    big = q("select line_status, invoice, stock_code, description, quantity, unit_price, customer_id, invoice_ts "
            "from staging.int_lines_classified where abs(quantity) >= 20000 and line_status <> 'overlap_duplicate' "
            "order by abs(quantity) desc, invoice")
    r.table(big, "{:.2f}")

    r.section("price errors: unit price above 10x the product's median selling price")
    pe = q("select count(*) n, count(customer_id) with_customer, sum(line_value) value from staging.int_lines_classified "
           "where line_status = 'price_error'").iloc[0]
    r.line(f"lines: {int(pe.n):,} (with a customer id: {int(pe.with_customer):,}); value removed: {pe.value:,.2f}")
    ex = q("select invoice, stock_code, description, quantity, unit_price, median_unit_price, customer_id, line_value "
           "from staging.int_lines_classified where line_status = 'price_error' and customer_id is not null "
           "order by quantity * unit_price desc, line_id limit 5")
    r.table(ex, "{:.2f}")

    r.line("same-day manual adjustments by the customers with price errors (how such errors were reversed):")
    adj = q("select a.invoice, a.stock_code, a.description, a.quantity, a.unit_price, a.customer_id, a.invoice_ts "
            "from staging.int_lines_classified a join (select distinct customer_id, invoice_date from "
            "staging.int_lines_classified where line_status = 'price_error' and customer_id is not null) e "
            "using (customer_id, invoice_date) where a.non_product_category = 'manual_adjustment' "
            "and a.line_status = 'non_product' order by a.invoice_ts, a.line_id")
    r.table(adj, "{:.2f}")

    r.section("non-product codes")
    np_ = q("select non_product_category, count(*) n, round(sum(line_value), 2) value from staging.int_lines_classified "
            "where line_status = 'non_product' group by 1 order by n desc, 1")
    r.table(np_, "{:,.2f}")

    r.section("cleaned model")
    sizes = q("select (select count(*) from main.fct_invoice_lines) fct_invoice_lines, "
              "(select count(*) from main.fct_orders) fct_orders, (select count(*) from main.dim_customer) dim_customer, "
              "(select count(*) from main.dim_customer where n_orders > 0) customers_with_orders, "
              "(select count(*) from main.dim_product) dim_product, (select count(*) from main.dim_date) dim_date").iloc[0]
    for k, v in sizes.items():
        r.line(f"{k}: {int(v):,}")
        r.data[k] = int(v)

    rr = paths.WAREHOUSE_DIR / "target" / "run_results.json"
    if rr.exists():
        res = json.loads(rr.read_text(encoding="utf-8"))["results"]
        tests = [x for x in res if x["unique_id"].startswith("test.")]
        passed = sum(x["status"] == "pass" for x in tests)
        r.section("dbt build")
        r.line(f"data tests: {passed} / {len(tests)} pass")
        r.data["dbt_tests"] = {"passed": passed, "total": len(tests)}
    r.save()


if __name__ == "__main__":
    main()
