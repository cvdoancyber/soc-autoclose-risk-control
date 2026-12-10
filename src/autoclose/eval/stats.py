"""Công cụ thống kê cho kế hoạch phân tích (docs/experiments.md, mục "Thống kê").

* Tính hợp lệ: kiểm định nhị thức một phía cho "tần suất vi phạm <= delta" và
  bound Clopper-Pearson, tính trên MỘT window chọn sẵn cho mỗi stream để các
  quan sát độc lập.
* Trung bình trên mọi cặp (stream, window) có khoảng tin cậy cluster bootstrap,
  lấy mẫu lại theo stream.
* So sánh theo cặp giữa các phương pháp trên cùng các stream dùng kiểm định
  Wilcoxon signed-rank với hiệu chỉnh Holm trong mỗi họ giả thuyết.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy import stats


def clopper_pearson(k: int, n: int, conf: float = 0.95, side: str = "two") -> tuple[float, float]:
    """Khoảng nhị thức chính xác; ``side`` là ``two``, ``lower`` hoặc ``upper`` (một phía)."""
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
    """p-value của ``H0: p <= p0`` so với ``p > p0`` (nhỏ = vi phạm rõ ràng)."""
    if n == 0:
        return 1.0
    return float(stats.binom.sf(k - 1, n, p0))


def simultaneous_cp_lower(k: np.ndarray, n: np.ndarray, conf: float = 0.95) -> np.ndarray:
    """Cận dưới Clopper-Pearson một phía, hợp lệ đồng thời cho mọi cấu hình (Bonferroni)."""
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
    """Ước lượng điểm và khoảng phân vị, lấy mẫu lại cả cụm (stream)."""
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
    """Kiểm định Wilcoxon signed-rank trên hiệu theo cặp ``a - b``; trả về (thống kê, p)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[~np.isnan(d)]
    if d.size == 0 or np.allclose(d, 0):
        return 0.0, 1.0
    res = stats.wilcoxon(d)
    return float(res.statistic), float(res.pvalue)


def holm(pvalues: np.ndarray) -> np.ndarray:
    """p-value đã hiệu chỉnh theo thủ tục step-down của Holm."""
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
    """Giữ một window cho mỗi stream, chọn bằng một lần rút có seed cố định trước khi xem kết quả.

    Lần rút chỉ phụ thuộc chỉ số stream và seed, nên mọi phương pháp và cấu hình
    dùng cùng một window của một stream.
    """
    out = []
    for stream, part in runs.groupby(stream_col, sort=True):
        windows = np.sort(part["window"].unique())
        rng = np.random.default_rng([seed, int(stream)])
        chosen = windows[rng.integers(0, windows.size)]
        out.append(part[part["window"] == chosen])
    return pd.concat(out, ignore_index=True) if out else runs.iloc[0:0]
