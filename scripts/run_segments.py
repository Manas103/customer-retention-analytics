"""Cohort retention and RFM (both computed in SQL by dbt), then k-means segmentation on log RFM.

Deterministic: fixed seeds, single-threaded scoring."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from cra import segments  # noqa: E402
from cra.report import Report  # noqa: E402
from cra.warehouse import connect  # noqa: E402


def main() -> None:
    r = Report("segments")
    con = connect()

    r.section("cohort retention (analytics.cohort_retention): share of each monthly cohort ordering k months later")
    cr = con.sql("select * from analytics.cohort_retention").df()
    piv = cr.pivot(index="cohort_month", columns="months_since_first", values="retention_rate")
    sizes = cr.groupby("cohort_month").cohort_size.first()
    show = piv[[k for k in (1, 2, 3, 6, 9, 12) if k in piv.columns]].copy()
    show.insert(0, "size", sizes)
    show = show.reset_index()
    show["cohort_month"] = show.cohort_month.astype(str)
    r.table(show, "{:.3f}")
    # weighted month-1 and month-3 retention for the cohorts that are genuinely new customers
    new = cr[(cr.cohort_month >= pd.Timestamp("2010-01-01"))]
    for k in (1, 3, 6, 12):
        sub = new[(new.months_since_first == k) & (~new.is_partial_month)]
        base = sizes[sizes.index.isin(sub.cohort_month)].sum()
        rate = sub.active_customers.sum() / base if base else float("nan")
        r.line(f"month-{k} retention, cohorts Jan 2010 onward, size-weighted: {rate:.3f} "
               f"({int(sub.active_customers.sum()):,} of {int(base):,} customers, {len(sub)} cohorts)")
        r.data[f"month{k}_retention_new_cohorts"] = float(rate)
    dec = cr[(cr.cohort_month == pd.Timestamp("2009-12-01")) & (cr.months_since_first == 1)].iloc[0]
    r.line(f"Dec 2009 cohort (mostly pre-existing customers) month-1 retention: {dec.retention_rate:.3f} of {int(dec.cohort_size):,}")
    r.data["dec2009_month1_retention"] = float(dec.retention_rate)

    rfm = con.sql("select * from analytics.customer_rfm order by customer_id").df()
    r.section(f"RFM segments (analytics.customer_rfm, quintile rules, snapshot 2011-12-09): {len(rfm):,} customers")
    seg = rfm.groupby("rfm_segment").agg(customers=("customer_id", "size"), revenue=("monetary", "sum"))
    seg["customer_share"] = seg.customers / seg.customers.sum()
    seg["revenue_share"] = seg.revenue / seg.revenue.sum()
    r.table(seg.sort_values("revenue", ascending=False).reset_index(), "{:,.3f}")
    r.data["rfm_segments"] = seg.reset_index().to_dict(orient="records")

    r.section("k-means on standardized log(recency), log(orders), log(net revenue): choosing k")
    x = segments.rfm_matrix(rfm)
    ks = segments.choose_k(x)
    r.table(ks, "{:.4f}")
    k_sil = int(ks.loc[ks.silhouette.idxmax(), "k"])
    k_bic = int(ks.loc[ks.gmm_bic.idxmin(), "k"])
    r.line(f"best silhouette: k = {k_sil} ({ks.silhouette.max():.4f}); lowest Gaussian-mixture BIC: k = {k_bic}")
    r.data.update(k_silhouette=k_sil, k_bic=k_bic, k_table=ks.to_dict(orient="records"))

    # rule, fixed before looking at segments: highest silhouette among k >= 3, because a 2-way split
    # cannot separate value from recency; the k = 2 split is printed too so the choice can be checked
    ks3 = ks[ks.k >= 3]
    k_use = int(ks3.loc[ks3.silhouette.idxmax(), "k"])
    r.line(f"segments used: k = {k_use} (highest silhouette among k >= 3)")
    from sklearn.cluster import KMeans
    km2 = KMeans(n_clusters=2, n_init=10, random_state=segments.SEED).fit(x)
    p2 = segments.profile(rfm, km2.labels_)
    r.line("for comparison, the k = 2 split:")
    r.table(p2[["segment", "name", "customers", "revenue_share", "median_recency_days", "median_orders",
                "median_revenue"]], "{:,.3f}")
    r.line(f"share of customers with exactly 1 order: {(rfm.frequency == 1).mean():.3f}; "
           "log(orders) takes few distinct values, which lets mixture components collapse onto single order "
           "counts, so BIC is reported but not used to pick k")
    r.data["k_used"] = k_use
    from sklearn.mixture import GaussianMixture
    gm = GaussianMixture(n_components=k_bic, covariance_type="full", n_init=3, random_state=segments.SEED).fit(x)
    lab = gm.predict(x)
    collapsed = [i for i in range(k_bic) if gm.covariances_[i][1, 1] < 1e-5]
    one_value = sum(len(set(x[lab == i, 1].round(6))) == 1 for i in collapsed)
    r.line(f"check: at k = {k_bic}, {len(collapsed)} of {k_bic} mixture components have orders-variance at the "
           f"1e-6 floor, {one_value} of them holding a single order count")
    r.data["gmm_collapsed_components"] = len(collapsed)
    km = KMeans(n_clusters=k_use, n_init=10, random_state=segments.SEED).fit(x)
    prof = segments.profile(rfm, km.labels_)
    r.section(f"k = {k_use} segments in business terms (sorted by revenue)")
    r.table(prof[["segment", "name", "customers", "customer_share", "revenue_share", "median_recency_days",
                  "median_orders", "median_revenue"]], "{:,.3f}")
    r.data["kmeans_segments"] = prof.to_dict(orient="records")
    out = rfm[["customer_id"]].assign(segment=km.labels_).merge(prof[["segment", "name"]], on="segment")
    con.close()
    from cra.paths import duckdb_path
    import duckdb
    with duckdb.connect(str(duckdb_path())) as w:
        w.execute("create or replace table analytics.customer_segments as select * from out")
    r.save()


if __name__ == "__main__":
    main()
