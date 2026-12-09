"""Label delays and label maturity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class DelayModel:
    """Lognormal time (hours) until an analyst verdict is recorded.

    Escalated incidents and audited incidents have separate medians. Delays
    are truncated at ``L_max``, the ``maturity_quantile`` quantile of the
    slower of the two distributions; this models a resolution deadline and
    guarantees that "decided at least ``L_max`` ago" implies "label available
    if observed" (assumption A4). Only matured incidents enter calibration,
    so delays that depend on the label cannot bias the estimates.
    """

    escalated_median_h: float = 2.0
    escalated_sigma: float = 0.5
    audited_median_h: float = 8.0
    audited_sigma: float = 0.5
    maturity_quantile: float = 0.99

    def l_max(self) -> float:
        z = float(stats.norm.ppf(self.maturity_quantile))
        return float(
            max(
                self.escalated_median_h * np.exp(self.escalated_sigma * z),
                self.audited_median_h * np.exp(self.audited_sigma * z),
            )
        )

    def sample(self, normals: np.ndarray, audited: np.ndarray) -> np.ndarray:
        """Delays from pre-drawn standard normals (common random numbers across methods)."""
        normals = np.asarray(normals, dtype=float)
        audited = np.asarray(audited, dtype=bool)
        med = np.where(audited, self.audited_median_h, self.escalated_median_h)
        sig = np.where(audited, self.audited_sigma, self.escalated_sigma)
        return np.minimum(med * np.exp(sig * normals), self.l_max())

    @classmethod
    def from_dict(cls, d: dict | None) -> DelayModel:
        return cls(**(d or {}))
