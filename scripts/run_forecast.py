"""Rolling-origin backtest of weekly unit forecasts for the top products: seasonal naive, naive, ETS,
ARIMA and a global LightGBM model; 12 origins through 2011, 4 weeks ahead each. Plus the 2010 vs 2011
holiday season on total weekly revenue.

Deterministic (statsmodels MLE, LightGBM deterministic mode). --quick runs 3 origins for CI."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cra import forecast as F  # noqa: E402
from cra.report import Report  # noqa: E402
from cra.warehouse import connect  # noqa: E402

H = 4
MODELS = ["seasonal_naive", "naive", "ets", "arima", "lightgbm"]


def boot_by_series(df: pd.DataFrame, n_boot: int, seed: int = 4) -> dict:
    """Percentile CI for each model's WAPE, resampling whole series (products) with replacement,
    and for each model's WAPE minus seasonal naive's on the same resample."""
    rng = np.random.default_rng(seed)
    series = df.series.unique()
    g = {(m, s): (d.actual.to_numpy(), d.pred.to_numpy()) for (m, s), d in df.groupby(["model", "series"])}
    draws = {m: [] for m in MODELS}
    for _ in range(n_boot):
        pick = rng.choice(series, len(series), replace=True)
        for m in MODELS:
            a = np.concatenate([g[(m, s)][0] for s in pick])
            p = np.concatenate([g[(m, s)][1] for s in pick])
            draws[m].append(F.wape(a, p))
    out = {}
    for a, b in (("lightgbm", "arima"), ("lightgbm", "ets"), ("arima", "ets")):
        d = np.array(draws[a]) - np.array(draws[b])
        out[f"{a} - {b}"] = {"lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}
    for m in MODELS:
        d = np.array(draws[m])
        diff = d - np.array(draws["seasonal_naive"])
        out[m] = {"lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
                  "diff_lo": float(np.percentile(diff, 2.5)), "diff_hi": float(np.percentile(diff, 97.5))}
    return out


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in MODELS:
        d = df[df.model == m]
        rows.append({"model": m, "WAPE": F.wape(d.actual, d.pred), "MAPE": F.mape(d.actual, d.pred),
                     "MASE": float((np.abs(d.actual - d.pred) / d.scale).mean()), "n": len(d)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--products", type=int, default=20)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--min-week-share", type=float, default=0.9)
    args = ap.parse_args()
    r = Report("forecast")
    con = connect()
    wide = F.weekly_panel(con, args.products, args.min_week_share)
    weeks = wide.index
    Y = wide.to_numpy().T  # (series, weeks)
    woy = np.array([pd.Timestamp(w).isocalendar().week for w in weeks])
    names = list(wide.columns)
    desc = con.execute("select stock_code, description from main.dim_product where stock_code in "
                       f"({','.join('?' * len(names))}) order by stock_code", names).df()
    r.section(f"panel: {len(names)} products x {len(weeks)} weeks ({weeks[0].date()} to {weeks[-1].date()})")
    for s, dsc in desc.itertuples(index=False):
        r.line(f"  {s}  {dsc}  total units {int(wide[s].sum()):,}, zero weeks {int((wide[s] == 0).sum())}")
    zero_all = int((wide.sum(axis=1) == 0).sum())
    r.line(f"weeks with zero sales across all of them (Christmas closure): {zero_all}")

    first_test = int(np.searchsorted(weeks, pd.Timestamp("2011-01-03")))
    origins = list(range(first_test - 1, len(weeks) - H, H))
    if args.quick:
        origins = origins[-3:]
    r.line(f"origins: {len(origins)} (last observed weeks {weeks[origins[0]].date()} .. {weeks[origins[-1]].date()}), "
           f"horizon 1-{H} weeks; test weeks {weeks[origins[0] + 1].date()} .. {weeks[origins[-1] + H].date()}")

    recs, t_fit = [], {m: 0.0 for m in MODELS}
    for o in origins:
        t0 = time.perf_counter()
        gb = F.gbm_forecast(Y, woy, o, H)
        t_fit["lightgbm"] += time.perf_counter() - t0
        for i, s in enumerate(names):
            ytr = Y[i, : o + 1]
            scale = F.mase_scale(ytr)
            preds = {}
            for m, fn in (("seasonal_naive", F.seasonal_naive), ("naive", F.naive), ("ets", F.ets), ("arima", F.arima)):
                t0 = time.perf_counter()
                preds[m] = fn(ytr, H)
                t_fit[m] += time.perf_counter() - t0
            preds["lightgbm"] = gb[i]
            for m, p in preds.items():
                for h in range(1, H + 1):
                    recs.append({"model": m, "series": s, "origin": o, "h": h, "week": weeks[o + h],
                                 "actual": Y[i, o + h], "pred": float(p[h - 1]), "scale": scale})
    df = pd.DataFrame(recs)

    r.section("all test weeks")
    tab = summarize(df)
    ci = boot_by_series(df, args.boot)
    tab["WAPE_lo"] = [ci[m]["lo"] for m in tab.model]
    tab["WAPE_hi"] = [ci[m]["hi"] for m in tab.model]
    tab["vs_snaive_lo"] = [ci[m]["diff_lo"] for m in tab.model]
    tab["vs_snaive_hi"] = [ci[m]["diff_hi"] for m in tab.model]
    r.table(tab, "{:.4f}")
    r.line("WAPE CIs: 95% bootstrap over products; vs_snaive: WAPE minus seasonal naive's on the same resample")
    for k in ("lightgbm - arima", "lightgbm - ets", "arima - ets"):
        a, b = k.split(" - ")
        est = float(tab.set_index("model").WAPE[a] - tab.set_index("model").WAPE[b])
        r.line(f"WAPE {k}: {est:+.4f} [{ci[k]['lo']:+.4f}, {ci[k]['hi']:+.4f}]")
        r.data[k] = {"est": est, **ci[k]}
    r.data["all"] = tab.to_dict(orient="records")

    r.section("by horizon (WAPE)")
    hz = df.groupby(["h", "model"]).apply(lambda d: F.wape(d.actual, d.pred), include_groups=False).unstack()
    r.table(hz[MODELS].reset_index(), "{:.4f}")
    r.data["by_horizon"] = hz.reset_index().to_dict(orient="records")

    q4 = df[df.week >= pd.Timestamp("2011-09-05")]
    r.section(f"holiday run-up only (test weeks from 2011-09-05, {q4.week.nunique()} weeks)")
    tq = summarize(q4)
    r.table(tq, "{:.4f}")
    cq = boot_by_series(q4, args.boot, seed=6)
    for k in ("lightgbm - arima", "lightgbm - ets"):
        a, b = k.split(" - ")
        est = float(tq.set_index("model").WAPE[a] - tq.set_index("model").WAPE[b])
        r.line(f"WAPE {k}: {est:+.4f} [{cq[k]['lo']:+.4f}, {cq[k]['hi']:+.4f}] (95% bootstrap over products)")
        r.data[f"q4 {k}"] = {"est": est, **cq[k]}
    wq = tq.set_index("model").WAPE
    r.line(f"WAPE lightgbm - seasonal_naive: {wq['lightgbm'] - wq['seasonal_naive']:+.4f} "
           f"[{cq['lightgbm']['diff_lo']:+.4f}, {cq['lightgbm']['diff_hi']:+.4f}] (95% bootstrap over products)")
    r.data["q4"] = tq.to_dict(orient="records")

    r.section("fit + forecast time per model, all origins (machine-dependent; shared desktop)")
    for m in MODELS:
        r.line(f"  {m}: {t_fit[m]:.2f} s")

    # ------------------------------------------------------------- holiday seasonality, total revenue
    r.section("holiday season, total weekly revenue (all product lines, guests included)")
    tot = con.execute("""
        select d.week_start, sum(f.revenue) as revenue, count(distinct f.invoice) as invoices
        from main.fct_invoice_lines f join main.dim_date d using (date_key)
        where not f.is_return and d.week_start between $a and $b group by 1 order by 1""",
                      {"a": pd.Timestamp(F.FIRST_WEEK).date(), "b": pd.Timestamp(F.LAST_WEEK).date()}).df()
    tot["revenue"] = tot.revenue.astype(float)
    tot = tot.set_index("week_start").reindex(weeks, fill_value=0.0)
    out = {}
    for yr in (2010, 2011):
        s = tot.revenue
        base = s[(s.index >= f"{yr}-02-01") & (s.index < f"{yr}-08-01")].mean()
        peak_season = s[(s.index >= f"{yr}-09-01") & (s.index < f"{yr}-12-01")]
        pk = peak_season.idxmax()
        out[yr] = {"feb_jul_mean": float(base), "sep_nov_mean": float(peak_season.mean()),
                   "uplift": float(peak_season.mean() / base), "peak_week": str(pk.date()), "peak": float(peak_season.max())}
        r.line(f"{yr}: Feb-Jul mean weekly revenue {base:,.0f}; Sep-Nov mean {peak_season.mean():,.0f} "
               f"(x{peak_season.mean() / base:.3f}); peak week {pk.date()} at {peak_season.max():,.0f}")
    yoy = out[2011]["sep_nov_mean"] / out[2010]["sep_nov_mean"] - 1
    yoy_base = out[2011]["feb_jul_mean"] / out[2010]["feb_jul_mean"] - 1
    r.line(f"Sep-Nov 2011 vs 2010: {yoy:+.2%}; Feb-Jul 2011 vs 2010: {yoy_base:+.2%}")
    sn = tot.revenue.shift(SEASON := F.SEASON)
    m = tot.index >= pd.Timestamp("2011-09-05")
    sn_wape = F.wape(tot.revenue[m], sn[m])
    r.line(f"seasonal naive (same week last year) on total revenue, test weeks from 2011-09-05: WAPE {sn_wape:.4f}")
    out.update(yoy_sep_nov=yoy, yoy_feb_jul=yoy_base, total_snaive_q4_wape=sn_wape)
    r.data["holiday"] = out
    con.close()
    # backtest forecasts and the weekly actuals, for the dashboard
    import duckdb
    from cra.paths import duckdb_path
    hist = wide.reset_index().melt(id_vars="week_start", var_name="series", value_name="units")
    weekly_total = tot.reset_index().rename(columns={"index": "week_start"})
    with duckdb.connect(str(duckdb_path())) as w:
        w.execute("create or replace table analytics.forecast_backtest as select * from df")
        w.execute("create or replace table analytics.weekly_units as select * from hist")
        w.execute("create or replace table analytics.weekly_revenue as select * from weekly_total")
    r.save()


if __name__ == "__main__":
    main()
