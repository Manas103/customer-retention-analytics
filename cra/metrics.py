"""Ranking and calibration metrics, with customer-level bootstrap intervals."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC AUC by the rank-sum identity (ties get average ranks), equal to sklearn's roc_auc_score."""
    y = np.asarray(y).astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pr_auc(y, s) -> float:
    return float(average_precision_score(y, s))


def bootstrap_ci(y, scores: dict, metric, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Point estimate and percentile CI for each score column, plus paired differences between columns.
    Every model is scored on the same resampled customers, so differences are paired."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    names = list(scores)
    point = {k: metric(y, scores[k]) for k in names}
    draws = {k: np.empty(n_boot) for k in names}
    n = len(y)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        for k in names:
            draws[k][b] = metric(yb, np.asarray(scores[k])[idx])
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    out = {k: {"est": point[k], "lo": float(np.nanpercentile(draws[k], lo)), "hi": float(np.nanpercentile(draws[k], hi))}
           for k in names}
    diffs = {}
    for i, a in enumerate(names):
        for b_ in names[i + 1:]:
            d = draws[a] - draws[b_]
            diffs[f"{a} - {b_}"] = {"est": point[a] - point[b_], "lo": float(np.nanpercentile(d, lo)),
                                    "hi": float(np.nanpercentile(d, hi))}
    return {"metrics": out, "diffs": diffs}


def brier(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean((p - y) ** 2))


def reliability(y, p, bins: int = 10):
    """Equal-count bins: mean predicted vs observed rate, and the expected calibration error."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    rows, ece = [], 0.0
    for chunk in np.array_split(order, bins):
        mp, mo = p[chunk].mean(), y[chunk].mean()
        rows.append((len(chunk), mp, mo))
        ece += len(chunk) / len(y) * abs(mp - mo)
    return rows, float(ece)


def capture_at(y, s, k: int, value=None) -> dict:
    """Outreach to the top-k scores: precision, lift over the base rate, share of positives captured,
    and (if value is given) share of the positives' value captured."""
    y = np.asarray(y).astype(bool)
    top = np.argsort(-np.asarray(s), kind="stable")[:k]
    prec = y[top].mean()
    out = {"k": k, "precision": float(prec), "base_rate": float(y.mean()), "lift": float(prec / y.mean()),
           "capture": float(y[top].sum() / y.sum())}
    if value is not None:
        v = np.asarray(value, float)
        out["value_capture"] = float(v[top][y[top]].sum() / v[y].sum())
    return out
