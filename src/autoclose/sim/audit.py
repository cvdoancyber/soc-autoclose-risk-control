"""Audit designs for closed incidents: uniform and active (Neyman) allocation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def neyman_allocation(
    v: np.ndarray, budget_rate: float, pi_min: float, pi_max: float = 1.0, iters: int = 100
) -> tuple[np.ndarray, float]:
    """Solve ``min sum v_i / pi_i  s.t.  mean(pi) = budget_rate, pi_min <= pi <= pi_max``.

    The solution is ``pi_i = clip(c * sqrt(v_i), pi_min, pi_max)`` with ``c`` found
    by bisection. With ``v = m(x)`` it minimises the variance of the HT estimate;
    with ``v = m(x)(1 - m(x))`` that of the DR estimate.
    Returns the probabilities and the constant ``c``.
    """
    root = np.sqrt(np.maximum(np.asarray(v, dtype=float), 0.0))
    n = root.size
    if n == 0:
        return np.empty(0), np.nan
    if budget_rate <= pi_min:
        return np.full(n, pi_min), 0.0
    if budget_rate >= pi_max:
        return np.full(n, pi_max), np.inf
    target = budget_rate * n

    def total(c: float) -> float:
        return float(np.clip(c * root, pi_min, pi_max).sum())

    lo, hi = 0.0, 1.0
    while total(hi) < target and hi < 1e15:
        hi *= 2.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if total(mid) < target:
            lo = mid
        else:
            hi = mid
    return np.clip(hi * root, pi_min, pi_max), hi


@dataclass
class AuditDesign:
    """Audit probability as a function of the model probability ``m``.

    The design for a window is fixed before the window starts, using only
    past data, so the propensities stay known and predictable.
    """

    kind: str = "uniform"
    rate: float = 0.0
    c: float = 0.0
    pi_min: float = 0.0
    estimator: str = "ht"

    @classmethod
    def uniform(cls, rate: float) -> AuditDesign:
        return cls(kind="uniform", rate=float(rate))

    @classmethod
    def fit_active(
        cls, m_reference: np.ndarray, budget_rate: float, pi_min: float, estimator: str = "ht"
    ) -> AuditDesign:
        """Fit ``c`` on incidents expected to be closed in the next window."""
        m_reference = np.asarray(m_reference, dtype=float)
        if m_reference.size == 0:
            return cls.uniform(max(budget_rate, pi_min))
        _, c = neyman_allocation(_variance_proxy(m_reference, estimator), budget_rate, pi_min)
        return cls(kind="active", c=float(c), pi_min=float(pi_min), estimator=estimator)

    def floor(self) -> float:
        """Smallest audit probability the design can give, known before the window."""
        if self.kind == "uniform":
            return float(self.rate)
        if not np.isfinite(self.c):
            return 1.0
        return float(self.pi_min)

    def probabilities(self, m: np.ndarray) -> np.ndarray:
        m = np.asarray(m, dtype=float)
        if self.kind == "uniform":
            return np.full(m.shape[0], self.rate)
        if not np.isfinite(self.c):
            return np.ones(m.shape[0])
        return np.clip(self.c * np.sqrt(_variance_proxy(m, self.estimator)), self.pi_min, 1.0)


def _variance_proxy(m: np.ndarray, estimator: str) -> np.ndarray:
    if estimator == "dr":
        return m * (1.0 - m)
    return m
