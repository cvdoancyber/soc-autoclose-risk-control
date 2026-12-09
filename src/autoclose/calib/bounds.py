"""One-sided tests for the mean of a variable in [0, 1].

Every test answers the same question: given observations ``w`` in [0, 1]
(in arrival order) and a threshold ``c``, can we reject
``H0: E[w] >= c`` at level ``delta``? Rejecting means the threshold being
tested is declared *safe*.

``c`` may also be one value per observation (per-unit ranges, when the audit
design changes between windows); the null is then ``E[w_i | past] >= c_i``
for every ``i``. Hoeffding's test is valid for independent observations; the
betting test for observations that arrive sequentially with predictable
designs (Ville's inequality). The empirical Bernstein bound of Maurer and
Pontil assumes identically distributed observations; in the closed loop the
design changes between windows, so it is reported as an ablation only.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def hoeffding_test(w: np.ndarray, c, delta: float) -> bool:
    """Reject if ``mean(w) + sqrt(log(1/delta) / (2n)) < mean(c)`` (Hoeffding, 1963)."""
    w = np.asarray(w, dtype=float)
    n = w.size
    if n == 0:
        return False
    return bool(w.mean() + np.sqrt(np.log(1.0 / delta) / (2.0 * n)) < float(np.mean(c)))


def bernstein_test(w: np.ndarray, c: float, delta: float) -> bool:
    """Empirical Bernstein bound of Maurer and Pontil (2009, Theorem 4).

    With probability at least ``1 - delta``,
    ``E[w] <= mean(w) + sqrt(2 V log(2/delta) / n) + 7 log(2/delta) / (3 (n - 1))``,
    where ``V`` is the unbiased sample variance.
    """
    w = np.asarray(w, dtype=float)
    n = w.size
    if n < 2:
        return False
    log_term = np.log(2.0 / delta)
    var = w.var(ddof=1)
    ucb = w.mean() + np.sqrt(2.0 * var * log_term / n) + 7.0 * log_term / (3.0 * (n - 1))
    return bool(ucb < float(np.mean(c)))


def betting_test(
    w: np.ndarray,
    c,
    delta: float,
    truncation: float = 0.75,
    known_n: bool = True,
) -> bool:
    """Testing by betting (Waudby-Smith and Ramdas, 2024).

    The capital ``K_t = prod_{i<=t} (1 + lambda_i (c - w_i))`` with predictable
    ``lambda_i`` in ``[0, truncation / (1 - c)]`` is a nonnegative supermartingale
    under ``H0: E[w_i | past] >= c``. By Ville's inequality
    ``P(sup_t K_t >= 1/delta) <= delta``, so ``H0`` is rejected as soon as the
    capital reaches ``1/delta``.

    ``lambda_i`` is the predictable plug-in of the paper: it uses running
    estimates of the mean and variance computed from ``w_1 .. w_{i-1}`` only.
    With ``known_n`` the fixed-sample-size form is used; otherwise the
    anytime form with ``t log(1 + t)``.
    """
    w = np.asarray(w, dtype=float)
    n = w.size
    if n == 0:
        return False
    c_arr = np.broadcast_to(np.asarray(c, dtype=float), w.shape)
    if np.all(c_arr >= 1.0):
        return True  # every term is <= 0: the constraint holds deterministically
    if np.all(c_arr <= 0.0):
        return False  # every term is >= 0: the constraint cannot be certified
    d = w - c_arr  # E[d_i | past] >= 0 under H0
    t = np.arange(1, n + 1, dtype=float)
    mu_hat = (0.5 - float(c_arr.mean()) + np.cumsum(d)) / (t + 1.0)  # prior: w = 1/2
    sig2 = (0.25 + np.cumsum((d - mu_hat) ** 2)) / (t + 1.0)
    sig2_prev = np.empty(n)
    sig2_prev[0] = 0.25
    sig2_prev[1:] = sig2[:-1]
    log_inv = np.log(1.0 / delta)
    if known_n:
        lam = np.sqrt(2.0 * log_inv / (n * sig2_prev))
    else:
        lam = np.sqrt(2.0 * log_inv / (sig2_prev * t * np.log1p(t)))
    cap = truncation / np.maximum(1.0 - c_arr, 1e-12)
    np.minimum(lam, cap, out=lam)
    lam[c_arr <= 0.0] = 0.0  # a term that can only be >= c carries no evidence
    log_capital = np.cumsum(np.log1p(-lam * d))
    return bool(log_capital.max() >= log_inv)


BOUND_TESTS: dict[str, Callable[[np.ndarray, float, float], bool]] = {
    "hoeffding": hoeffding_test,
    "eb": bernstein_test,
    "bernstein": bernstein_test,
    "betting": betting_test,
}
