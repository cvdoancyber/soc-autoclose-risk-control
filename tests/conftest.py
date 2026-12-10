"""Hàm dùng chung: incident i.i.d. có đường FNR biết trước và một selective-label design."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from autoclose.calib import CalibrationSet

POS = (4.0, 1.5)  # phân phối score của incident thật
NEG = (1.5, 4.0)  # phân phối score của incident lành tính


def true_fnr(tau: float) -> float:
    """FNR chính xác của "đóng nếu s <= tau" với bộ sinh bên dưới."""
    return float(stats.beta.cdf(tau, *POS))


def draw_incidents(rng: np.random.Generator, n: int, prevalence: float = 0.35):
    y = (rng.random(n) < prevalence).astype(float)
    s = np.where(y == 1, rng.beta(*POS, size=n), rng.beta(*NEG, size=n))
    return s, y


def selective_labels(
    rng: np.random.Generator, s: np.ndarray, y: np.ndarray, tau_deployed: float, q: float
) -> CalibrationSet:
    """Escalate s > tau_deployed (quan sát được label); audit incident bị đóng với xác suất q."""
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
