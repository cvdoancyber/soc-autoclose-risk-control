"""Threshold rules used as baselines and as the oracle."""

from __future__ import annotations

import numpy as np

from .bounds import BOUND_TESTS
from .calset import CalibrationSet
from .estimators import fnr_naive
from .select import NO_AUTOCLOSE, score_grid


def oracle_threshold(s: np.ndarray, y: np.ndarray, beta: float) -> float:
    """Largest threshold with empirical FNR at most ``beta`` on fully known labels.

    The returned value closes exactly the incidents scored strictly below the
    ``(k + 1)``-th smallest positive score, with ``k = floor(beta * n_pos)``.
    ``+inf`` means everything can be closed.
    """
    s = np.asarray(s, dtype=float)
    pos = np.sort(s[np.asarray(y) == 1])
    if pos.size == 0:
        return np.inf
    k = int(np.floor(beta * pos.size + 1e-12))
    if k >= pos.size:
        return np.inf
    return float(np.nextafter(pos[k], -np.inf))


def fixed_threshold_from_labels(s: np.ndarray, y: np.ndarray, beta: float) -> float:
    """Baseline B0: threshold set once on fully labeled history so that FNR = beta."""
    return oracle_threshold(s, y, beta)


def naive_threshold(cs: CalibrationSet, beta: float, grid_size: int = 200) -> float:
    """Baseline B1: recalibrate on observed labels as if they were a random sample.

    Closed incidents that were not audited have no label, so true incidents
    that the policy misses mostly disappear from the sample and the FNR is
    underestimated.
    """
    taus = score_grid(cs.s, grid_size)
    if taus.size == 0:
        return NO_AUTOCLOSE
    fnr = fnr_naive(cs.s, cs.y, cs.observed, taus)
    ok = taus[fnr <= beta]
    return float(ok.max()) if ok.size else NO_AUTOCLOSE


def conformal_threshold(cs: CalibrationSet, beta: float) -> float:
    """Baseline B2: lower (auto-close) threshold of split conformal deferral.

    With ``n`` exchangeable calibration scores of true incidents and
    ``k = floor((n + 1) * beta)``, closing scores strictly below the ``k``-th
    smallest one misses a new true incident with probability at most
    ``k / (n + 1) <= beta``. The guarantee needs fully labeled, exchangeable
    true incidents; here the calibration positives are the observed ones only.
    """
    pos = np.sort(cs.s[cs.observed & (cs.y == 1)])
    k = int(np.floor((pos.size + 1) * beta + 1e-12))
    if k < 1:
        return NO_AUTOCLOSE
    return float(np.nextafter(pos[k - 1], -np.inf))


def audit_only_threshold(
    cs: CalibrationSet,
    alpha: float,
    delta: float,
    grid_size: int = 200,
    bound: str = "betting",
    min_audited: int = 100,
) -> float:
    """Baseline B3: certify the false omission rate from audit samples only.

    This re-implements, in the SOC setting, the idea of authorising automation
    from fresh audits drawn at a constant rate. For a candidate ``tau``, take
    the incidents decided while a threshold of at least ``tau`` was in force:
    all of them with ``s <= tau`` were closed, so the audited ones form a
    uniform random sample of that region and their labels are Bernoulli with
    mean ``FOR(tau)``. A test martingale checks ``FOR(tau) <= alpha``.
    Candidates with fewer than ``min_audited`` such samples are skipped (a
    label-free filter); the rest are tested in increasing order and the walk
    stops at the first failure, which is valid when the FOR is nondecreasing
    in ``tau``. Audit-only evidence can keep or shrink the automated region,
    never extend it, and once automation has been revoked for the whole
    calibration period no new evidence arrives.
    """
    if cs.deployed is None:
        raise ValueError("the audit-only baseline needs the deployed thresholds")
    if cs.n == 0:
        return NO_AUTOCLOSE
    finite = cs.deployed[np.isfinite(cs.deployed) | (cs.deployed == np.inf)]
    if finite.size == 0 or finite.max() == -np.inf:
        return NO_AUTOCLOSE
    audited = cs.observed & (cs.s <= cs.deployed)
    taus = score_grid(cs.s, grid_size)
    taus = taus[taus <= finite.max()]
    test = BOUND_TESTS[bound]
    best = NO_AUTOCLOSE
    for tau in taus:
        sample = audited & (cs.deployed >= tau) & (cs.s <= tau)
        if sample.sum() < min_audited:
            continue
        if not test(cs.y[sample], alpha, delta):
            break
        best = float(tau)
    return best
