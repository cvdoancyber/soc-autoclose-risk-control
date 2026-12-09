"""Feature helpers that never look into the future.

Rules enforced here and in the pipelines:

* features of a decision unit use only evidence time-stamped at or before its
  decision time;
* statistics that use labels (historical true-positive rates of detectors and
  tenants) are computed on the training phase S1 only and then frozen; for S1
  units themselves they are computed out of fold, so a unit never sees its
  own label;
* vocabularies (which categories get their own column) are chosen on S1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def as_seconds(t) -> np.ndarray:
    """Times as float seconds: datetimes relative to their minimum, numbers unchanged."""
    t = pd.Series(t).reset_index(drop=True)
    if pd.api.types.is_datetime64_any_dtype(t):
        return (t - t.min()).dt.total_seconds().to_numpy(dtype=float)
    return t.to_numpy(dtype=float)


def assign_phases(t: pd.Series, fracs: tuple[float, float, float] = (0.4, 0.1, 0.5)) -> np.ndarray:
    """Split units in time order: the first 40% S1, the next 10% S2, the rest S3."""
    if abs(sum(fracs) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    order = np.argsort(as_seconds(t), kind="mergesort")
    n = len(order)
    phase = np.empty(n, dtype=object)
    c1, c2 = int(round(fracs[0] * n)), int(round((fracs[0] + fracs[1]) * n))
    phase[order[:c1]] = "S1"
    phase[order[c1:c2]] = "S2"
    phase[order[c2:]] = "S3"
    return phase


def heldout_tenants(orgs: pd.Series, frac: float, seed: int = 0) -> set:
    """Choose ``frac`` of the tenants to hold out entirely (new-tenant experiment E5)."""
    uniq = np.array(sorted(pd.unique(orgs).tolist(), key=str))
    k = int(round(frac * uniq.size))
    rng = np.random.default_rng(seed)
    return set(rng.choice(uniq, size=k, replace=False).tolist()) if k else set()


def bayes_rate(successes: pd.Series, counts: pd.Series, prior_mean: float, strength: float) -> pd.Series:
    """Smoothed rate ``(successes + strength * prior) / (counts + strength)``."""
    return (successes + strength * prior_mean) / (counts + strength)


def time_blocks(t: pd.Series, n_blocks: int) -> np.ndarray:
    """Contiguous time blocks used as folds for out-of-fold statistics."""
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
    """Historical rate of ``labels`` per key, learned on training rows only.

    Training rows get the rate from the other folds; all other rows get the
    rate from the whole training set. Unknown keys get ``prior_mean``.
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
    """Number of earlier units of the same group within ``window`` before each unit (no labels).

    ``window`` is a ``Timedelta`` for datetime inputs, or a number in the units of ``times``.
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
    """Per-unit counts of the ``k`` most frequent values (chosen on ``vocab_mask`` rows).

    Other values are counted in ``<prefix>__other``.
    """
    values = pd.Series(np.asarray(values, dtype=object))
    unit = pd.Series(np.asarray(unit))
    vocab = values[np.asarray(vocab_mask, dtype=bool)].dropna().value_counts().index[:k]
    mapped = values.where(values.isin(vocab), other="other").fillna("other")
    table = pd.crosstab(unit, mapped)
    table.columns = [f"{prefix}__{c}" for c in table.columns]
    table.index.name = None
    return table
