r"""Design-based estimators of the auto-close risk under selective labels.

Notation (see ``docs/method.md``)
---------------------------------
For incident :math:`i` with score :math:`s_i` and label :math:`Y_i`:

* :math:`O_i = 1` if the label is observed (escalated, or closed and audited)
  and matured by calibration time;
* :math:`p_i = P(O_i = 1 \mid X_i, \text{past})` is known by design;
* :math:`u_i` is an unbiased proxy of :math:`Y_i` given :math:`X_i`:

  - Horvitz-Thompson (HT): :math:`u_i = O_i Y_i / p_i`;
  - doubly robust (DR): :math:`u_i = m(X_i) + O_i (Y_i - m(X_i)) / p_i`,
    unbiased for any :math:`m` fixed before the window.

Two risks are supported for the policy "close if :math:`s \le \tau`":

* false negative rate (FNR), :math:`R(\tau) = P(s \le \tau \mid Y = 1)`, with
  :math:`R(\tau) \le \beta \iff E[Y(1\{s \le \tau\} - \beta)] \le 0`;
* false omission rate (FOR), :math:`P(Y = 1 \mid s \le \tau)`, with
  :math:`\mathrm{FOR}(\tau) \le \alpha \iff E[1\{s \le \tau\}(Y - \alpha)] \le 0`.

Replacing :math:`Y_i` by :math:`u_i` gives bounded terms :math:`z_i(\tau)` whose
mean has the sign of the constraint, so a one-sided bound on a single mean
decides whether :math:`\tau` is safe.
"""

from __future__ import annotations

import numpy as np

RISKS = ("fnr", "for")
ESTIMATORS = ("ht", "dr")


def proxy_ht(y: np.ndarray, observed: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Horvitz-Thompson proxy ``O_i Y_i / p_i`` (0 where the label is not observed)."""
    y = np.asarray(y, dtype=float)
    observed = np.asarray(observed, dtype=bool)
    p = np.asarray(p, dtype=float)
    out = np.zeros(y.shape[0], dtype=float)
    out[observed] = y[observed] / p[observed]
    return out


def proxy_dr(y: np.ndarray, observed: np.ndarray, p: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Doubly robust proxy ``m_i + O_i (Y_i - m_i) / p_i``."""
    y = np.asarray(y, dtype=float)
    observed = np.asarray(observed, dtype=bool)
    p = np.asarray(p, dtype=float)
    out = np.asarray(m, dtype=float).copy()
    out[observed] += (y[observed] - out[observed]) / p[observed]
    return out


def proxy_range(estimator: str, pi_floor):
    """Deterministic range ``[u_lo, u_hi]`` of the proxy when ``p_i >= pi_floor``.

    HT: ``u`` is 0 or ``1/p`` with ``p >= pi_floor``.
    DR: with ``m`` in [0, 1], ``u`` lies in ``[-(1/pi_floor - 1), 1/pi_floor]``.
    ``pi_floor`` may be one constant or one value per unit (each unit's floor
    must be fixed before that unit is observed).
    """
    f = np.asarray(pi_floor, dtype=float)
    if np.any(~((f > 0) & (f <= 1))):
        raise ValueError("pi_floor must lie in (0, 1]")
    if estimator == "ht":
        lo, hi = np.zeros_like(f), 1.0 / f
    elif estimator == "dr":
        lo, hi = -(1.0 / f - 1.0), 1.0 / f
    else:
        raise ValueError(f"unknown estimator {estimator!r}")
    if f.ndim == 0:
        return float(lo), float(hi)
    return lo, hi


def linear_terms(u: np.ndarray, s: np.ndarray, tau: float, risk: str, level: float) -> np.ndarray:
    """Terms ``z_i(tau)`` whose mean is ``<= 0`` exactly when the risk is ``<= level``."""
    closed = (np.asarray(s) <= tau).astype(float)
    u = np.asarray(u, dtype=float)
    if risk == "fnr":
        return u * (closed - level)
    if risk == "for":
        return closed * (u - level)
    raise ValueError(f"unknown risk {risk!r}")


def term_range(u_lo, u_hi, risk: str, level: float):
    """Range ``[lo, hi]`` of ``z_i(tau)`` implied by the proxy range; ``lo <= 0 <= hi``.

    Works elementwise when the proxy range is given per unit.
    """
    u_lo, u_hi = np.asarray(u_lo, dtype=float), np.asarray(u_hi, dtype=float)
    if risk == "fnr":
        cands = [u_lo * (1 - level), -u_lo * level, u_hi * (1 - level), -u_hi * level]
    elif risk == "for":
        cands = [np.zeros_like(u_lo), u_lo - level, u_hi - level]
    else:
        raise ValueError(f"unknown risk {risk!r}")
    lo = np.minimum(np.minimum.reduce(cands), 0.0)
    hi = np.maximum(np.maximum.reduce(cands), 0.0)
    if lo.ndim == 0:
        return float(lo), float(hi)
    return lo, hi


def to_unit_interval(z: np.ndarray, lo, hi):
    """Map ``z`` from ``[lo, hi]`` to ``[0, 1]``; return the image ``c`` of 0.

    ``lo`` and ``hi`` may be constants or one value per unit. With a constant
    range ``mean(z) <= 0`` becomes ``mean(w) <= c``; with per-unit ranges each
    unit has its own ``c_i`` and ``E[z_i] <= 0`` becomes ``E[w_i] <= c_i``.
    """
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    if np.any(~(hi > lo)):
        raise ValueError("empty range")
    w = (np.asarray(z, dtype=float) - lo) / (hi - lo)
    np.clip(w, 0.0, 1.0, out=w)  # guards against rounding only
    c = (0.0 - lo) / (hi - lo)
    return w, (float(c) if c.ndim == 0 else c)


def fnr_hajek(s: np.ndarray, u_ht: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Ratio (Hajek) estimate of the FNR curve from HT weights; for reporting only."""
    s = np.asarray(s, dtype=float)
    u = np.asarray(u_ht, dtype=float)
    taus = np.atleast_1d(np.asarray(taus, dtype=float))
    den = u.sum()
    if den <= 0:
        return np.zeros(taus.shape[0])
    order = np.argsort(s)
    s_sorted, cum = s[order], np.cumsum(u[order])
    k = np.searchsorted(s_sorted, taus, side="right")
    num = np.where(k > 0, cum[np.maximum(k - 1, 0)], 0.0)
    return num / den


def fnr_naive(s: np.ndarray, y: np.ndarray, observed: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """FNR among labeled incidents only, ignoring how they were selected (baseline B1)."""
    s = np.asarray(s, dtype=float)
    pos = np.asarray(observed, dtype=bool) & (np.asarray(y) == 1)
    return fnr_empirical(s[pos], np.ones(int(pos.sum())), taus)


def fnr_empirical(s: np.ndarray, y: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Empirical FNR curve on fully known labels (evaluation and oracle)."""
    s = np.asarray(s, dtype=float)
    taus = np.atleast_1d(np.asarray(taus, dtype=float))
    pos = np.sort(s[np.asarray(y) == 1])
    if pos.size == 0:
        return np.zeros(taus.shape[0])
    return np.searchsorted(pos, taus, side="right") / pos.size
