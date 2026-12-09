"""Statistical tools for the analysis plan (docs/experiments.md, section "Statistics").

* Validity: a one-sided binomial test of "violation frequency <= delta" and
  Clopper-Pearson bounds, computed on ONE pre-selected window per stream so
  that the observations are independent.
* Averages over all (stream, window) pairs get cluster-bootstrap intervals
  that resample streams.
* Paired comparisons between methods on the same streams use the Wilcoxon
  signed-rank test with Holm's correction within each family of hypotheses.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy import stats


def clopper_pearson(k: int, n: int, conf: float = 0.95, side: str = "two") -> tuple[float, float]:
    """Exact binomial interval; ``side`` is ``two``, ``lower`` or ``upper`` (one-sided)."""
    if n == 0:
        return 0.0, 1.0
    alpha = 1 - conf
    a = alpha / 2 if side == "two" else alpha
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - a, k + 1, n - k))
    if side == "lower":
        return lo, 1.0
    if side == "upper":
        return 0.0, hi
    return lo, hi


def binom_test_greater(k: int, n: int, p0: float) -> float:
    """p-value of ``H0: p <= p0`` against ``p > p0`` (small = clear violation)."""
    if n == 0:
        return 1.0
    return float(stats.binom.sf(k - 1, n, p0))


def simultaneous_cp_lower(k: np.ndarray, n: np.ndarray, conf: float = 0.95) -> np.ndarray:
    """One-sided lower Clopper-Pearson bounds valid simultaneously over all configurations (Bonferroni)."""
    k, n = np.asarray(k), np.asarray(n)
    m = max(k.size, 1)
    level = 1 - (1 - conf) / m
    return np.array([clopper_pearson(int(a), int(b), level, side="lower")[0] for a, b in zip(k, n)])


def cluster_bootstrap_ci(
    values: np.ndarray,
    clusters: np.ndarray,
    stat: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 2000,
    conf: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and percentile interval, resampling whole clusters (streams)."""
    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)
    ok = ~np.isnan(values)
    values, clusters = values[ok], clusters[ok]
    if values.size == 0:
        return np.nan, np.nan, np.nan
    ids, inverse = np.unique(clusters, return_inverse=True)
    groups = [values[inverse == g] for g in range(ids.size)]
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, ids.size, ids.size)
        boots[b] = stat(np.concatenate([groups[i] for i in pick]))
    a = (1 - conf) / 2
    return float(stat(values)), float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))


def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Wilcoxon signed-rank test on paired differences ``a - b``; returns (statistic, p)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[~np.isnan(d)]
    if d.size == 0 or np.allclose(d, 0):
        return 0.0, 1.0
    res = stats.wilcoxon(d)
    return float(res.statistic), float(res.pvalue)


def holm(pvalues: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def one_window_per_stream(runs: pd.DataFrame, seed: int = 0, stream_col: str = "stream") -> pd.DataFrame:
    """Keep one window per stream, chosen by a seeded draw fixed before looking at results.

    The draw depends only on the stream index and the seed, so every method
    and configuration uses the same window of a given stream.
    """
    out = []
    for stream, part in runs.groupby(stream_col, sort=True):
        windows = np.sort(part["window"].unique())
        rng = np.random.default_rng([seed, int(stream)])
        chosen = windows[rng.integers(0, windows.size)]
        out.append(part[part["window"] == chosen])
    return pd.concat(out, ignore_index=True) if out else runs.iloc[0:0]
