"""Threshold selection by fixed-sequence testing (RCPS and Learn then Test).

The risk of "close if s <= tau" is nondecreasing in ``tau``. Testing the
hypotheses ``H_k: risk(tau_k) > level`` in increasing order of ``tau`` at
level ``delta`` each, and stopping at the first one that cannot be rejected,
controls the probability of declaring any unsafe threshold safe at ``delta``
without splitting ``delta`` over the grid (Bates et al., 2021; Angelopoulos
et al., 2025).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .bounds import BOUND_TESTS
from .calset import CalibrationSet
from .estimators import (
    linear_terms,
    proxy_dr,
    proxy_ht,
    proxy_range,
    term_range,
    to_unit_interval,
)

NO_AUTOCLOSE = -np.inf
"""Threshold that closes nothing; returned when no candidate can be certified."""


def score_grid(s: np.ndarray, size: int = 200) -> np.ndarray:
    """Candidate thresholds: ``size`` quantiles of the scores (uses no labels)."""
    s = np.asarray(s, dtype=float)
    if s.size == 0:
        return np.empty(0)
    return np.unique(np.quantile(s, np.linspace(0.0, 1.0, int(size))))


def fixed_sequence(taus: np.ndarray, is_safe: Callable[[float], bool]) -> tuple[float, int]:
    """Walk up the sorted grid and stop at the first threshold that is not certified.

    Returns the last certified threshold (``NO_AUTOCLOSE`` if none) and the
    number of certified thresholds.
    """
    tau_hat, n_safe = NO_AUTOCLOSE, 0
    for tau in np.sort(np.asarray(taus, dtype=float)):
        if not is_safe(float(tau)):
            break
        tau_hat, n_safe = float(tau), n_safe + 1
    return tau_hat, n_safe


def rcps_threshold(
    cs: CalibrationSet,
    *,
    level: float,
    delta: float,
    pi_floor: float | np.ndarray | None = None,
    bound: str = "betting",
    estimator: str = "ht",
    risk: str = "fnr",
    grid: np.ndarray | None = None,
    grid_size: int = 200,
    weights: np.ndarray | None = None,
    w_max: float | None = None,
    procedure: str = "auto",
    min_region: int | None = None,
) -> float:
    """Largest threshold whose risk is certified to be at most ``level``.

    Parameters
    ----------
    cs
        Calibration data (hidden labels already masked).
    level
        Target ``beta`` for the FNR, or ``alpha`` for the FOR.
    delta
        Error probability of the certificate.
    pi_floor
        Lower bound on the propensities that sets the range of the terms:
        one constant for all incidents, or one value per incident, each fixed
        by the audit design before that incident arrived. ``None`` uses
        ``cs.floor``. Per-incident floors give each term its own range, which
        keeps the evidence of incidents decided under a generous design (the
        warm-up, a window that closed nothing) at full strength. A floor of 0
        (closed incidents that could never be audited) makes the risk
        unidentifiable and nothing is certified.
    bound
        ``"hoeffding"``, ``"eb"`` or ``"betting"``.
    estimator
        ``"ht"`` (Horvitz-Thompson) or ``"dr"`` (doubly robust, needs ``cs.m``).
    risk
        ``"fnr"`` or ``"for"``.
    weights, w_max
        Optional density-ratio weights in ``[0, w_max]`` (covariate shift between
        tenants). The guarantee then holds only as far as the weights are exact.
    procedure
        ``"fixed_sequence"`` (default) needs a risk that is nondecreasing in
        ``tau``: true for the FNR, and for the FOR when the probability of a true
        incident increases with the score. ``"bonferroni"`` tests every grid
        point at ``delta / K`` and keeps the largest certified one; it needs no
        monotonicity but is conservative.
    min_region
        The fixed sequence starts at the first candidate whose region
        ``{s <= tau}`` holds at least this many incidents (uses no labels).
        The FOR has almost no evidence at very small ``tau``, so its default is
        1000; the FNR uses every incident at every ``tau`` and starts at 0.
    """
    if cs.n == 0:
        return NO_AUTOCLOSE
    if pi_floor is None:
        if cs.floor is None:
            raise ValueError("give pi_floor or a calibration set with floors")
        pi_floor = cs.floor
    floor = np.asarray(pi_floor, dtype=float)
    if np.any(cs.p < floor - 1e-12):
        raise ValueError("a propensity is below pi_floor; the certificate would be invalid")
    if np.any(floor <= 0):
        return NO_AUTOCLOSE  # some closed incidents could never be audited (M3)
    if estimator == "ht":
        u = proxy_ht(cs.y, cs.observed, cs.p)
    elif estimator == "dr":
        if cs.m is None:
            raise ValueError("the doubly robust estimator needs model probabilities m")
        u = proxy_dr(cs.y, cs.observed, cs.p, cs.m)
    else:
        raise ValueError(f"unknown estimator {estimator!r}")
    u_lo, u_hi = proxy_range(estimator, floor if floor.ndim else float(floor))
    lo, hi = term_range(u_lo, u_hi, risk, level)
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        if w_max is None:
            raise ValueError("w_max must be a constant fixed in advance")
        weights = np.clip(weights, 0.0, w_max)
        lo, hi = lo * w_max, hi * w_max
    try:
        test = BOUND_TESTS[bound]
    except KeyError as exc:
        raise ValueError(f"unknown bound {bound!r}") from exc
    taus = score_grid(cs.s, grid_size) if grid is None else np.asarray(grid, dtype=float)

    if procedure == "auto":
        procedure = "fixed_sequence"
    if procedure not in ("fixed_sequence", "bonferroni"):
        raise ValueError(f"unknown procedure {procedure!r}")
    if min_region is None:
        min_region = 0 if risk == "fnr" else 1000
    if min_region > 0 and taus.size:
        region = np.searchsorted(np.sort(cs.s), taus, side="right")
        taus = taus[region >= min_region]
    delta_k = delta if procedure == "fixed_sequence" else delta / max(len(taus), 1)

    def is_safe(tau: float) -> bool:
        z = linear_terms(u, cs.s, tau, risk, level)
        if weights is not None:
            z = z * weights
        w, c = to_unit_interval(z, lo, hi)
        return test(w, c, delta_k)

    if procedure == "fixed_sequence":
        tau_hat, _ = fixed_sequence(taus, is_safe)
        return tau_hat
    certified = [float(tau) for tau in taus if is_safe(float(tau))]
    return max(certified) if certified else NO_AUTOCLOSE
