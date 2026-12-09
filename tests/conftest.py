"""Shared helpers: i.i.d. incidents with a known FNR curve and a selective-label design."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from autoclose.calib import CalibrationSet

POS = (4.0, 1.5)  # score distribution of true incidents
NEG = (1.5, 4.0)  # score distribution of benign incidents


def true_fnr(tau: float) -> float:
    """Exact FNR of "close if s <= tau" for the generator below."""
    return float(stats.beta.cdf(tau, *POS))


def draw_incidents(rng: np.random.Generator, n: int, prevalence: float = 0.35):
    y = (rng.random(n) < prevalence).astype(float)
    s = np.where(y == 1, rng.beta(*POS, size=n), rng.beta(*NEG, size=n))
    return s, y


def selective_labels(
    rng: np.random.Generator, s: np.ndarray, y: np.ndarray, tau_deployed: float, q: float
) -> CalibrationSet:
    """Escalate s > tau_deployed (label observed); audit closed incidents with probability q."""
    closed = s <= tau_deployed
    audited = closed & (rng.random(s.shape[0]) < q)
    observed = ~closed | audited
    p = np.where(closed, q, 1.0)
    y_obs = np.where(observed, y, np.nan)
    m = np.full(s.shape[0], 0.35)
    return CalibrationSet(s=s, y=y_obs, observed=observed, p=p, m=m)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(20261209)
