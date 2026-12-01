"""Churn backtest: features up to each cutoff, label from the next 90 days, train only on earlier
cutoffs whose label windows have closed. Recency rule vs logistic regression vs LightGBM.

Deterministic (fixed seeds, LightGBM deterministic mode). --boot sets the bootstrap resamples."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cra import churn, metrics  # noqa: E402
from cra.report import Report  # noqa: E402
from cra.warehouse import connect  # noqa: E402

CUTOFFS = ["2010-06-01", "2010-09-01", "2010-12-01", "2011-03-01", "2011-06-01", "2011-09-01"]
TEST_CUTOFFS = ["2010-12-01", "2011-03-01", "2011-06-01", "2011-09-01"]
CAPACITY = 500  # customers the retention team can contact per quarter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--capacity", type=int, default=CAPACITY)
    args = ap.parse_args()
    r = Report("churn")
    con = connect()
    frames = {c: churn.features_at(con, c) for c in CUTOFFS}

    r.section("panel: customers with an order in the 365 days before each cutoff; churned = no order in the next 90")
    for c, f in frames.items():
        r.line(f"cutoff {c}: {len(f):,} customers, churn rate {f.churned.mean():.3f}")
    r.line("note: before 2010-12-01 the 365-day lookback is cut short by the data start (2009-12-01)")
    r.data["panel"] = {c: {"n": len(f), "churn_rate": float(f.churned.mean())} for c, f in frames.items()}

    pooled, results = [], {}
    for t in TEST_CUTOFFS:
        train_cs = churn.train_cutoffs_for(t, CUTOFFS)
        tr = pd.concat([frames[c] for c in train_cs], ignore_index=True)
        te = frames[t]
        X, y, Xt, yt = tr[churn.FEATURES], tr.churned.to_numpy(), te[churn.FEATURES], te.churned.to_numpy()
        lr = churn.logistic_model().fit(X, y)
        gb = churn.gbm_model().fit(X, y)
        p_lr, p_gb = lr.predict_proba(Xt)[:, 1], gb.predict_proba(Xt)[:, 1]
        scores = {"recency": te.recency_days.to_numpy(float), "logistic": p_lr, "lightgbm": p_gb}
        r.section(f"test cutoff {t}: train on {', '.join(train_cs)} ({len(tr):,} rows), test {len(te):,} customers, "
                  f"churn rate {yt.mean():.3f}")
        a = metrics.bootstrap_ci(yt, scores, metrics.auc, n_boot=args.boot, seed=1)
        p = metrics.bootstrap_ci(yt, scores, metrics.pr_auc, n_boot=args.boot, seed=2)
        rows = []
        for m in scores:
            cap = metrics.capture_at(yt, scores[m], args.capacity, value=te.revenue_365)
            row = {"model": m, "auc": a["metrics"][m]["est"], "auc_lo": a["metrics"][m]["lo"],
                   "auc_hi": a["metrics"][m]["hi"], "pr_auc": p["metrics"][m]["est"], "pr_lo": p["metrics"][m]["lo"],
                   "pr_hi": p["metrics"][m]["hi"], f"prec@{args.capacity}": cap["precision"], "lift": cap["lift"],
                   "capture": cap["capture"], "rev_capture": cap["value_capture"]}
            if m != "recency":
                prob = p_lr if m == "logistic" else p_gb
                row["brier"] = metrics.brier(yt, prob)
                row["ece"] = metrics.reliability(yt, prob)[1]
                row["mean_pred"] = float(prob.mean())
            rows.append(row)
        tab = pd.DataFrame(rows)
        r.table(tab, "{:.3f}")
        r.line("paired bootstrap AUC differences (95% CI):")
        for k, d in a["diffs"].items():
            r.line(f"  {k}: {d['est']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]")
        results[t] = {"table": rows, "auc_diffs": a["diffs"], "pr_diffs": p["diffs"], "n": len(te),
                      "churn_rate": float(yt.mean())}
        pooled.append(pd.DataFrame({"cutoff": t, "y": yt, "p_lr": p_lr, "p_gb": p_gb, "recency": scores["recency"],
                                    "customer_id": te.customer_id, "revenue_365": te.revenue_365}))
        if t == TEST_CUTOFFS[-1]:
            imp = pd.Series(gb.booster_.feature_importance("gain"), index=churn.FEATURES).sort_values(ascending=False)
            r.line("LightGBM gain importance at the last cutoff (share of total):")
            for k, v in (imp / imp.sum()).head(8).items():
                r.line(f"  {k}: {v:.3f}")
            r.data["importance_last"] = (imp / imp.sum()).to_dict()
            latest = te.assign(churn_risk=p_gb)
    r.data["cutoffs"] = results

    pool = pd.concat(pooled, ignore_index=True)
    r.section("pooled over the 4 test cutoffs")
    wins = {k: sum(results[t]["auc_diffs"][k]["lo"] > 0 for t in TEST_CUTOFFS) for k in
            ("logistic - lightgbm", "recency - lightgbm", "recency - logistic")}
    lgb_over_lr = sum(results[t]["auc_diffs"]["logistic - lightgbm"]["hi"] < 0 for t in TEST_CUTOFFS)
    lr_over_lgb = wins["logistic - lightgbm"]
    r.line(f"H6 LightGBM AUC > logistic AUC with the 95% CI excluding zero: {lgb_over_lr} of {len(TEST_CUTOFFS)} cutoffs "
           f"(logistic significantly higher: {lr_over_lgb})")
    lgb_over_rec = sum(results[t]["auc_diffs"]["recency - lightgbm"]["hi"] < 0 for t in TEST_CUTOFFS)
    lr_over_rec = sum(results[t]["auc_diffs"]["recency - logistic"]["hi"] < 0 for t in TEST_CUTOFFS)
    r.line(f"LightGBM AUC > recency rule (CI excludes zero): {lgb_over_rec} of {len(TEST_CUTOFFS)}; "
           f"logistic > recency: {lr_over_rec} of {len(TEST_CUTOFFS)}")
    r.data["h6"] = {"lightgbm_beats_logistic": lgb_over_lr, "logistic_beats_lightgbm": lr_over_lgb,
                    "lightgbm_beats_recency": lgb_over_rec, "logistic_beats_recency": lr_over_rec}
    for name, col in (("logistic", "p_lr"), ("lightgbm", "p_gb")):
        rows, ece = metrics.reliability(pool.y, pool[col])
        r.line(f"{name} calibration, pooled ({len(pool):,} customer-quarters): Brier {metrics.brier(pool.y, pool[col]):.4f}, "
               f"ECE {ece:.4f}")
        for n, mp, mo in rows:
            r.line(f"  bin n={n:5d}  predicted {mp:.3f}  observed {mo:.3f}")
        r.data[f"pooled_{name}"] = {"brier": metrics.brier(pool.y, pool[col]), "ece": ece,
                                    "auc": metrics.auc(pool.y, pool[col])}
    for m, col in (("recency", "recency"), ("logistic", "p_lr"), ("lightgbm", "p_gb")):
        caps = [metrics.capture_at(g.y, g[col], args.capacity, g.revenue_365) for _, g in pool.groupby("cutoff")]
        r.line(f"{m}: mean over cutoffs at {args.capacity} contacts per quarter: precision "
               f"{np.mean([c['precision'] for c in caps]):.3f}, lift {np.mean([c['lift'] for c in caps]):.2f}, "
               f"churners captured {np.mean([c['capture'] for c in caps]):.3f}")
        r.data[f"capacity_{m}"] = {k: float(np.mean([c[k] for c in caps])) for k in caps[0]}
    # ranking by churn probability alone fills the list with small accounts; ranking by expected revenue
    # at risk (probability x last-365-day revenue) is the alternative a retention team would compare
    caps = [metrics.capture_at(g.y, g.p_lr * g.revenue_365, args.capacity, g.revenue_365) for _, g in pool.groupby("cutoff")]
    r.line(f"logistic x revenue_365 (expected revenue at risk): precision {np.mean([c['precision'] for c in caps]):.3f}, "
           f"churners captured {np.mean([c['capture'] for c in caps]):.3f}, churners' prior-year revenue captured "
           f"{np.mean([c['value_capture'] for c in caps]):.3f}")
    for m in ("recency", "logistic", "lightgbm"):
        r.line(f"  vs {m} ranking: churners' prior-year revenue captured {r.data[f'capacity_{m}']['value_capture']:.3f}")
    r.data["capacity_value_weighted"] = {k: float(np.mean([c[k] for c in caps])) for k in caps[0]}
    con.close()

    # the risk list the dashboard shows: latest cutoff scored by LightGBM
    import duckdb
    from cra.paths import duckdb_path
    keep = latest[["customer_id", "cutoff", "churn_risk", "churned", "recency_days", "orders_365", "revenue_365"]]
    with duckdb.connect(str(duckdb_path())) as w:
        w.execute("create or replace table analytics.churn_risk as select * from keep")
    r.save()


if __name__ == "__main__":
    main()
