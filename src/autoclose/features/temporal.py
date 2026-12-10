"""Các hàm tạo feature không bao giờ nhìn vào tương lai.

Quy tắc được bảo đảm ở đây và trong các pipeline:

* feature của một đơn vị quyết định chỉ dùng bằng chứng có dấu thời gian không
  muộn hơn thời điểm quyết định của nó;
* các thống kê dùng label (tỷ lệ true-positive lịch sử của detector và tenant)
  chỉ được tính trên giai đoạn huấn luyện S1 rồi cố định; với chính các đơn vị
  của S1, chúng được tính theo kiểu out-of-fold, nên một đơn vị không bao giờ
  thấy label của chính nó;
* bộ từ vựng (category nào có cột riêng) được chọn trên S1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def as_seconds(t) -> np.ndarray:
    """Thời gian dạng số giây (float): datetime tính tương đối so với giá trị nhỏ nhất, số giữ nguyên."""
    t = pd.Series(t).reset_index(drop=True)
    if pd.api.types.is_datetime64_any_dtype(t):
        return (t - t.min()).dt.total_seconds().to_numpy(dtype=float)
    return t.to_numpy(dtype=float)


def assign_phases(t: pd.Series, fracs: tuple[float, float, float] = (0.4, 0.1, 0.5)) -> np.ndarray:
    """Chia các đơn vị theo thứ tự thời gian: 40% đầu là S1, 10% kế tiếp là S2, phần còn lại là S3."""
    if abs(sum(fracs) - 1.0) > 1e-9:
        raise ValueError("các tỷ lệ phải có tổng bằng 1")
    order = np.argsort(as_seconds(t), kind="mergesort")
    n = len(order)
    phase = np.empty(n, dtype=object)
    c1, c2 = int(round(fracs[0] * n)), int(round((fracs[0] + fracs[1]) * n))
    phase[order[:c1]] = "S1"
    phase[order[c1:c2]] = "S2"
    phase[order[c2:]] = "S3"
    return phase


def heldout_tenants(orgs: pd.Series, frac: float, seed: int = 0) -> set:
    """Chọn tỷ lệ ``frac`` tenant để giữ lại hoàn toàn (thực nghiệm tenant mới E5)."""
    uniq = np.array(sorted(pd.unique(orgs).tolist(), key=str))
    k = int(round(frac * uniq.size))
    rng = np.random.default_rng(seed)
    return set(rng.choice(uniq, size=k, replace=False).tolist()) if k else set()


def bayes_rate(successes: pd.Series, counts: pd.Series, prior_mean: float, strength: float) -> pd.Series:
    """Tỷ lệ đã làm trơn ``(successes + strength * prior) / (counts + strength)``."""
    return (successes + strength * prior_mean) / (counts + strength)


def time_blocks(t: pd.Series, n_blocks: int) -> np.ndarray:
    """Các khối thời gian liên tiếp dùng làm fold cho thống kê out-of-fold."""
    order = np.argsort(as_seconds(t), kind="mergesort")
    blocks = np.empty(len(order), dtype=int)
    for k, chunk in enumerate(np.array_split(order, n_blocks)):
        blocks[chunk] = k
    return blocks


def out_of_fold_rate(
    keys: pd.Series,
    labels: pd.Series,
    train: np.ndarray,
    fold: np.ndarray,
    prior_mean: float,
    strength: float = 20.0,
) -> np.ndarray:
    """Tỷ lệ lịch sử của ``labels`` theo từng khóa, chỉ học trên các dòng huấn luyện.

    Dòng huấn luyện nhận tỷ lệ tính từ các fold khác; mọi dòng còn lại nhận tỷ lệ
    tính trên toàn bộ tập huấn luyện. Khóa chưa biết nhận ``prior_mean``.
    """
    keys = pd.Series(np.asarray(keys))
    labels = pd.Series(np.asarray(labels, dtype=float))
    train = np.asarray(train, dtype=bool)
    fold = np.asarray(fold)
    out = np.full(len(keys), prior_mean, dtype=float)

    def rates(mask: np.ndarray) -> pd.Series:
        g = labels[mask].groupby(keys[mask])
        return bayes_rate(g.sum(), g.count(), prior_mean, strength)

    full = rates(train)
    rest = ~train
    out[rest] = keys[rest].map(full).fillna(prior_mean).to_numpy()
    for f in np.unique(fold[train]):
        in_f = train & (fold == f)
        r = rates(train & (fold != f))
        out[in_f] = keys[in_f].map(r).fillna(prior_mean).to_numpy()
    return out


def trailing_count(times: pd.Series, groups: pd.Series, window: pd.Timedelta | float) -> np.ndarray:
    """Số đơn vị trước đó cùng nhóm trong ``window`` trước mỗi đơn vị (không dùng label).

    ``window`` là một ``Timedelta`` với đầu vào datetime, hoặc một số theo đơn vị của ``times``.
    """
    tv = as_seconds(times)
    g = pd.Series(np.asarray(groups)).reset_index(drop=True)
    width = window.total_seconds() if isinstance(window, pd.Timedelta) else float(window)
    out = np.zeros(tv.shape[0], dtype=np.int64)
    for _, idx in g.groupby(g, sort=False).indices.items():
        ts = tv[idx]
        order = np.argsort(ts, kind="mergesort")
        sorted_t = ts[order]
        start = np.searchsorted(sorted_t, sorted_t - width, side="left")
        first_equal = np.searchsorted(sorted_t, sorted_t, side="left")
        out[idx[order]] = first_equal - start
    return out


def top_counts(
    unit: pd.Series,
    values: pd.Series,
    vocab_mask: np.ndarray,
    k: int,
    prefix: str,
) -> pd.DataFrame:
    """Số đếm theo từng đơn vị của ``k`` giá trị phổ biến nhất (chọn trên các dòng ``vocab_mask``).

    Các giá trị khác được đếm vào ``<prefix>__other``.
    """
    values = pd.Series(np.asarray(values, dtype=object))
    unit = pd.Series(np.asarray(unit))
    vocab = values[np.asarray(vocab_mask, dtype=bool)].dropna().value_counts().index[:k]
    mapped = values.where(values.isin(vocab), other="other").fillna("other")
    table = pd.crosstab(unit, mapped)
    table.columns = [f"{prefix}__{c}" for c in table.columns]
    table.index.name = None
    return table
