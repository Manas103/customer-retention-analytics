"""Test helpers used exactly as docs/hypotheses.md specifies."""
from __future__ import annotations

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_effectsize, proportions_ztest


def two_proportions(x1: int, n1: int, x2: int, n2: int) -> dict:
    """Two-sided z-test of p1 = p2, with the Newcombe (Wilson score) 95% interval for p1 - p2."""
    z, p = proportions_ztest([x1, x2], [n1, n2])
    lo, hi = confint_proportions_2indep(x1, n1, x2, n2, method="newcomb", compare="diff")
    return {"n1": n1, "x1": x1, "p1": x1 / n1, "n2": n2, "x2": x2, "p2": x2 / n2, "diff": x1 / n1 - x2 / n2,
            "lo": float(lo), "hi": float(hi), "z": float(z), "p": float(p)}


def log_ratio_welch(a: np.ndarray, b: np.ndarray) -> dict:
    """Welch t-test on log values; the estimate is the ratio of geometric means a / b with a 95% CI."""
    la, lb = np.log(a), np.log(b)
    t, p = stats.ttest_ind(la, lb, equal_var=False)
    va, vb = la.var(ddof=1) / len(la), lb.var(ddof=1) / len(lb)
    se = np.sqrt(va + vb)
    dof = (va + vb) ** 2 / (va ** 2 / (len(la) - 1) + vb ** 2 / (len(lb) - 1))
    d = la.mean() - lb.mean()
    q = stats.t.ppf(0.975, dof)
    return {"ratio": float(np.exp(d)), "lo": float(np.exp(d - q * se)), "hi": float(np.exp(d + q * se)),
            "t": float(t), "p": float(p), "n1": len(a), "n2": len(b)}


def cluster_boot_mean_diff(vals_a, groups_a, vals_b, groups_b, n_boot=2000, seed=5) -> tuple[float, float, float]:
    """Difference in mean order value (a - b), resampling customers (clusters) within each period."""
    rng = np.random.default_rng(seed)

    def prep(v, g):
        v, g = np.asarray(v, float), np.asarray(g)
        order = np.argsort(g, kind="stable")
        v, g = v[order], g[order]
        _, start, count = np.unique(g, return_index=True, return_counts=True)
        sums = np.add.reduceat(v, start)
        return sums, count

    sa, ca = prep(vals_a, groups_a)
    sb, cb = prep(vals_b, groups_b)
    est = sa.sum() / ca.sum() - sb.sum() / cb.sum()
    d = np.empty(n_boot)
    for i in range(n_boot):
        ia, ib = rng.integers(0, len(sa), len(sa)), rng.integers(0, len(sb), len(sb))
        d[i] = sa[ia].sum() / ca[ia].sum() - sb[ib].sum() / cb[ib].sum()
    return float(est), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def holm(pvals: list[float], alpha: float = 0.05) -> tuple[list[bool], list[float]]:
    reject, padj, _, _ = multipletests(pvals, alpha=alpha, method="holm")
    return list(map(bool, reject)), list(map(float, padj))


def n_per_arm(p0: float, lift: float, alpha: float = 0.05, power: float = 0.8) -> int:
    es = proportion_effectsize(p0 + lift, p0)
    return int(np.ceil(NormalIndPower().solve_power(effect_size=es, alpha=alpha, power=power, ratio=1.0)))


def min_detectable_lift(p0: float, n_arm: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest absolute lift detectable with n_arm per arm (bisection on the exact power function)."""
    lo, hi = 1e-6, 1 - p0 - 1e-6
    for _ in range(100):
        mid = (lo + hi) / 2
        pw = NormalIndPower().power(effect_size=proportion_effectsize(p0 + mid, p0), nobs1=n_arm, alpha=alpha, ratio=1.0)
        lo, hi = (mid, hi) if pw < power else (lo, mid)
    return hi
