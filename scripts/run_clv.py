"""BG/NBD + Gamma-Gamma fitted on the first year, scored on the second, against a repeat-last-year
baseline. Deterministic (maximum likelihood; bootstrap with a fixed seed)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cra import clv  # noqa: E402
from cra.report import Report  # noqa: E402
from cra.warehouse import connect  # noqa: E402

# the first split was the plan; the second was added after the first showed a large over-forecast,
# to see whether 18 months of history instead of 12 fixes it (it is labeled as a follow-up in the output)
SPLITS = [("2010-12-09", 365, "planned"), ("2011-06-09", 183, "follow-up")]


def paired_boot(err_a, err_b, n_boot, seed=3):
    rng = np.random.default_rng(seed)
    n = len(err_a)
    d = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        d[b] = err_a[i].mean() - err_b[i].mean()
    return float(err_a.mean() - err_b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def top_share(actual, score, frac=0.1):
    k = int(round(len(actual) * frac))
    top = np.argsort(-np.asarray(score), kind="stable")[:k]
    return float(np.asarray(actual)[top].sum() / np.asarray(actual).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    r = Report("clv")
    con = connect()
    for CALIB_END, HOLDOUT_DAYS, kind in SPLITS:
        r.data[CALIB_END] = run_split(r, con, CALIB_END, HOLDOUT_DAYS, kind, args.boot)
    r.save()


def run_split(r, con, CALIB_END, HOLDOUT_DAYS, kind, n_boot) -> dict:
    out = {}
    df = clv.summary(con, CALIB_END, HOLDOUT_DAYS)
    r.section(f"[{kind}] calibration: orders up to {CALIB_END}; holdout: the next {HOLDOUT_DAYS} days")
    r.line(f"customers: {len(df):,}; with a repeat purchase day in calibration: {(df.frequency > 0).sum():,}")
    r.line(f"holdout: {int((df.holdout_purchases > 0).sum()):,} of them bought again; "
           f"actual purchase days {int(df.holdout_purchases.sum()):,}, revenue {df.holdout_revenue.sum():,.2f}")
    bgf, ggf, pen = clv.fit(df)
    r.line(f"fit: maximum likelihood, L2 penalizer {pen}" + (" (unpenalized fit did not converge)" if pen else ""))
    r.line("BG/NBD parameters: " + ", ".join(f"{k}={v:.4f}" for k, v in bgf.params_.items()))
    r.line("Gamma-Gamma parameters: " + ", ".join(f"{k}={v:.4f}" for k, v in ggf.params_.items()))
    rep = df[(df.frequency > 0) & (df.monetary_value > 0)]
    rho = pearsonr(rep.frequency, rep.monetary_value)[0]
    r.line(f"Gamma-Gamma assumes spend is independent of frequency: Pearson r = {rho:.4f} over {len(rep):,} repeat customers")
    out.update(n=len(df), bgnbd=dict(bgf.params_), gamma_gamma=dict(ggf.params_), freq_monetary_r=rho)
    a_, b_ = bgf.params_['a'], bgf.params_['b']
    r.line(f"implied probability of dropping out after a repeat purchase, a/(a+b) = {a_ / (a_ + b_):.4f}")

    p = clv.naive(clv.predict(bgf, ggf, df, HOLDOUT_DAYS))
    if not np.isfinite(p.pred_revenue).all():
        # seen on the small CI sample: the penalized fit puts both dropout parameters at 0, where the
        # conditional expectation is 0/0; there is nothing honest to score, so say so and stop
        r.line("BG/NBD fit is degenerate (dropout parameters at the boundary): predictions undefined, split not scored")
        out["degenerate"] = True
        return out
    ya, ra = p.holdout_purchases.to_numpy(float), p.holdout_revenue.to_numpy(float)

    r.section("purchase days in the holdout window, per customer")
    rows = []
    for name, col in (("BG/NBD", "pred_purchases"), ("same window last year", "naive_purchases")):
        e = p[col].to_numpy(float)
        rows.append({"model": name, "MAE": np.abs(e - ya).mean(), "RMSE": np.sqrt(((e - ya) ** 2).mean()),
                     "spearman": spearmanr(e, ya)[0], "total_pred": e.sum(), "total_actual": ya.sum(),
                     "total_bias_pct": 100 * (e.sum() / ya.sum() - 1)})
    r.table(pd.DataFrame(rows), "{:,.4f}")
    d = paired_boot(np.abs(p.pred_purchases.to_numpy() - ya), np.abs(p.naive_purchases.to_numpy() - ya), n_boot)
    r.line(f"MAE difference BG/NBD minus baseline: {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}] (95% paired bootstrap)")
    out["purchases"] = {"table": rows, "mae_diff": d}

    r.section("revenue in the holdout window, per customer")
    rows = []
    for name, col in (("BG/NBD x Gamma-Gamma", "pred_revenue"), ("same window last year", "naive_revenue")):
        e = p[col].to_numpy(float)
        rows.append({"model": name, "MAE": np.abs(e - ra).mean(), "spearman": spearmanr(e, ra)[0],
                     "top10%_capture": top_share(ra, e, 0.1), "top20%_capture": top_share(ra, e, 0.2),
                     "total_pred": e.sum(), "total_actual": ra.sum(), "total_bias_pct": 100 * (e.sum() / ra.sum() - 1)})
    r.table(pd.DataFrame(rows), "{:,.4f}")
    d = paired_boot(np.abs(p.pred_revenue.to_numpy() - ra), np.abs(p.naive_revenue.to_numpy() - ra), n_boot)
    r.line(f"MAE difference model minus baseline: {d[0]:+,.2f} [{d[1]:+,.2f}, {d[2]:+,.2f}] (95% paired bootstrap)")
    r.line(f"oracle top 10% (customers ranked by their own holdout revenue) holds {top_share(ra, ra, 0.1):.4f} of it")
    out["revenue"] = {"table": rows, "mae_diff": d, "oracle_top10": top_share(ra, ra, 0.1)}

    r.section("actual vs predicted holdout purchase days, by calibration repeat count")
    b = p.assign(bucket=np.minimum(p.frequency, 7)).groupby("bucket").agg(
        customers=("customer_id", "size"), actual=("holdout_purchases", "mean"), bgnbd=("pred_purchases", "mean"),
        naive=("naive_purchases", "mean"))
    b.index = [f"{i}" if i < 7 else "7+" for i in b.index]
    r.table(b.reset_index().rename(columns={"index": "repeat_days"}), "{:.3f}")
    out["by_frequency"] = b.reset_index().to_dict(orient="records")

    r.section("by month of first purchase: the Dec 2009 group includes long-standing customers (data starts then)")
    p["first_month"] = (pd.Timestamp(CALIB_END) - pd.to_timedelta(p["T"], unit="D")).dt.to_period("M").astype(str)
    g = p.assign(is_dec09=p.first_month == "2009-12").groupby("is_dec09").agg(
        customers=("customer_id", "size"), actual=("holdout_purchases", "sum"), bgnbd=("pred_purchases", "sum"))
    g["bias_pct"] = 100 * (g.bgnbd / g.actual - 1)
    r.table(g.reset_index(), "{:,.2f}")
    out["by_dec09"] = g.reset_index().to_dict(orient="records")
    r.save()


if __name__ == "__main__":
    main()
