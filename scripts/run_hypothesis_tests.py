"""Runs H1 to H5 and the power analysis exactly as docs/hypotheses.md states them (committed before
this file existed). Deterministic."""
from __future__ import annotations

import sys
from pathlib import Path

from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cra import hypothesis as H  # noqa: E402
from cra.report import Report  # noqa: E402
from cra.warehouse import connect  # noqa: E402

FIRSTS_SQL = """
with firsts as (
    select customer_id, invoice, date_key as first_day, revenue as first_value
    from main.fct_orders
    qualify row_number() over (partition by customer_id order by invoice_ts, invoice) = 1
)
select f.customer_id, f.first_day, f.first_value, c.country = 'United Kingdom' as is_uk,
    exists (select 1 from main.fct_orders o where o.customer_id = f.customer_id
            and o.date_key > f.first_day and o.date_key <= f.first_day + interval 90 day) as repeat90
from firsts f join main.dim_customer c using (customer_id)
"""


def prop_line(r, name, res, label1, label2):
    r.line(f"{name}: {label1} {res['x1']:,}/{res['n1']:,} = {res['p1']:.4f}; {label2} {res['x2']:,}/{res['n2']:,} = "
           f"{res['p2']:.4f}; difference {res['diff']:+.4f} [95% CI {res['lo']:+.4f}, {res['hi']:+.4f}], "
           f"z = {res['z']:.3f}, p = {res['p']:.4g}")


def main() -> None:
    r = Report("hypothesis_tests")
    con = connect()
    f = con.sql(FIRSTS_SQL).df()
    f["first_day"] = f.first_day.astype("datetime64[us]")
    f["first_value"] = f.first_value.astype(float)
    res = {}

    r.section("H1 holiday-season acquisition: Q4 2010 vs Jan-Sep 2010 first orders, 90-day repeat")
    q4 = f[(f.first_day >= "2010-10-01") & (f.first_day <= "2010-12-31")]
    rest = f[(f.first_day >= "2010-01-01") & (f.first_day <= "2010-09-30")]
    res["H1"] = H.two_proportions(int(q4.repeat90.sum()), len(q4), int(rest.repeat90.sum()), len(rest))
    prop_line(r, "H1", res["H1"], "Q4 2010", "Jan-Sep 2010")

    coh = f[(f.first_day >= "2010-01-01") & (f.first_day <= "2011-08-31")]
    med = float(coh.first_value.median())
    r.section(f"H2 first-basket size: above vs at-or-below the median first order ({med:,.2f}), cohorts Jan 2010-Aug 2011")
    big, small = coh[coh.first_value > med], coh[coh.first_value <= med]
    res["H2"] = H.two_proportions(int(big.repeat90.sum()), len(big), int(small.repeat90.sum()), len(small))
    res["H2"]["median_first_order"] = med
    prop_line(r, "H2", res["H2"], "above median", "at or below")

    r.section("H3 domestic vs international: UK vs non-UK, same cohorts")
    uk, intl = coh[coh.is_uk], coh[~coh.is_uk]
    res["H3"] = H.two_proportions(int(uk.repeat90.sum()), len(uk), int(intl.repeat90.sum()), len(intl))
    prop_line(r, "H3", res["H3"], "UK", "non-UK")

    r.section("H4 year-over-year order value: Sep-Nov 2011 vs Sep-Nov 2010 (known customers' orders)")
    o = con.sql("""select customer_id, revenue::double as revenue, year(date_key) as yr from main.fct_orders
                   where month(date_key) between 9 and 11 and year(date_key) in (2010, 2011)""").df()
    a, b = o[o.yr == 2011], o[o.yr == 2010]
    res["H4"] = H.log_ratio_welch(a.revenue.to_numpy(), b.revenue.to_numpy())
    est, lo, hi = H.cluster_boot_mean_diff(a.revenue, a.customer_id, b.revenue, b.customer_id)
    res["H4"].update(mean_2011=float(a.revenue.mean()), mean_2010=float(b.revenue.mean()), mean_diff=est,
                     mean_diff_lo=lo, mean_diff_hi=hi)
    h4 = res["H4"]
    r.line(f"H4: orders 2011 {h4['n1']:,}, 2010 {h4['n2']:,}; geometric-mean ratio 2011/2010 {h4['ratio']:.4f} "
           f"[95% CI {h4['lo']:.4f}, {h4['hi']:.4f}], Welch t = {h4['t']:.3f}, p = {h4['p']:.4g}")
    r.line(f"    arithmetic means 2011 {h4['mean_2011']:,.2f} vs 2010 {h4['mean_2010']:,.2f}: difference {est:+,.2f} "
           f"[95% customer bootstrap CI {lo:+,.2f}, {hi:+,.2f}]")

    r.section("H5 returns and next-year activity: customers ordering in 2010, returned in 2010 vs not, ordered in 2011")
    c = con.sql("""
        with c10 as (select distinct customer_id from main.fct_orders where year(date_key) = 2010),
        ret as (select distinct customer_id from main.fct_invoice_lines where is_return and year(date_key) = 2010
                and customer_id is not null),
        o11 as (select distinct customer_id from main.fct_orders where year(date_key) = 2011)
        select c10.customer_id, ret.customer_id is not null as returned, o11.customer_id is not null as ordered_2011
        from c10 left join ret using (customer_id) left join o11 using (customer_id)""").df()
    rt, nr = c[c.returned], c[~c.returned]
    res["H5"] = H.two_proportions(int(rt.ordered_2011.sum()), len(rt), int(nr.ordered_2011.sum()), len(nr))
    prop_line(r, "H5", res["H5"], "returned in 2010", "no return")

    r.section("Holm-Bonferroni across H1-H5, alpha 0.05")
    keys = ["H1", "H2", "H3", "H4", "H5"]
    rej, padj = H.holm([res[k]["p"] for k in keys])
    for k, rj, pa in zip(keys, rej, padj):
        res[k]["p_holm"], res[k]["reject"] = pa, rj
        r.line(f"{k}: raw p = {res[k]['p']:.4g}, Holm-adjusted p = {pa:.4g} -> "
               + ("reject the null" if rj else "no evidence of a difference at this sample size"))

    r.section("power: retention offer to lapsing customers at 2011-09-01")
    lap = con.sql("""
        with active as (select distinct customer_id from main.fct_orders
                        where date_key >= date '2010-09-01' and date_key < date '2011-09-01'),
        recent as (select distinct customer_id from main.fct_orders
                   where date_key >= date '2011-09-01' - interval 90 day and date_key < date '2011-09-01'),
        later as (select distinct customer_id from main.fct_orders
                  where date_key >= date '2011-09-01' and date_key < date '2011-09-01' + interval 90 day)
        select a.customer_id, l.customer_id is not null as reordered
        from active a left join recent rc using (customer_id) left join later l using (customer_id)
        where rc.customer_id is null""").df()
    n, x = len(lap), int(lap.reordered.sum())
    p0 = x / n
    lo, hi = proportion_confint(x, n, method="wilson")
    r.line(f"lapsing customers (ordered in the prior 365 days, not in the last 90): {n:,}; "
           f"reordered within 90 days without any offer: {x:,} = {p0:.4f} [Wilson 95% CI {lo:.4f}, {hi:.4f}]")
    pw = {"n": n, "control_rate": p0, "lo": lo, "hi": hi, "n_per_arm": {}}
    for lift in (0.02, 0.03, 0.05, 0.10):
        k = H.n_per_arm(p0, lift)
        pw["n_per_arm"][lift] = k
        r.line(f"  +{lift * 100:.0f} points ({p0:.3f} -> {p0 + lift:.3f}): {k:,} per arm, {2 * k:,} total "
               f"({'fits' if 2 * k <= n else 'does not fit'} in one quarter's {n:,})")
    mde = H.min_detectable_lift(p0, n // 2)
    pw["mde_all"] = mde
    r.line(f"randomizing all {n:,} 50/50: minimum detectable lift {mde * 100:.2f} points at alpha 0.05, power 0.8")
    res["power"] = pw
    r.data = res
    r.save()


if __name__ == "__main__":
    main()
