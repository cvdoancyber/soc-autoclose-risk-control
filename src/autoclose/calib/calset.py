"""The data a calibrator is allowed to see."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CalibrationSet:
    """Incidents available for calibration at one point in time.

    Parameters
    ----------
    s
        Scores of the incidents (higher means more suspicious).
    y
        Labels (1 = true incident). Must be ``NaN`` for every incident whose
        outcome is not observed at calibration time: closed and not audited,
        or not yet matured. The constructor enforces this, so a calibrator
        cannot read a hidden label by accident.
    observed
        ``O_i``: the label is observed and matured.
    p
        ``p_i = P(O_i = 1 | X_i, past)``, known by design: 1 for escalated
        incidents, the audit probability for closed incidents. It may be 0
        for closed incidents when no audits are planned; their risk is then
        not identifiable and certified calibrators refuse to auto-close.
    m
        Calibrated model probability ``m(X_i)``, fixed before the window.
    group
        Optional tenant group of each incident (for Mondrian calibration).
    features
        Optional covariates used to estimate density ratios between tenants.
    deployed
        Optional threshold that was in force when each incident was decided
        (used by the audit-only baseline).
    floor
        Optional lower bound on ``p_i`` fixed by the audit design *before* the
        incident arrived: the audit rate of a uniform design, ``pi_min`` of an
        active design, 1 when the deployed threshold closed nothing. It sets
        the range of each incident's term in the certificate.
    """

    s: np.ndarray
    y: np.ndarray
    observed: np.ndarray
    p: np.ndarray
    m: np.ndarray | None = None
    group: np.ndarray | None = None
    features: np.ndarray | None = None
    deployed: np.ndarray | None = None
    floor: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.s = np.asarray(self.s, dtype=float)
        n = self.s.shape[0]
        self.y = np.asarray(self.y, dtype=float)
        self.observed = np.asarray(self.observed, dtype=bool)
        self.p = np.asarray(self.p, dtype=float)
        for name in ("y", "observed", "p"):
            if getattr(self, name).shape[0] != n:
                raise ValueError(f"{name} has length {getattr(self, name).shape[0]}, expected {n}")
        if self.m is not None:
            self.m = np.asarray(self.m, dtype=float)
            if self.m.shape[0] != n:
                raise ValueError("m has the wrong length")
            if np.any((self.m < 0) | (self.m > 1)):
                raise ValueError("m must lie in [0, 1]")
        if self.group is not None:
            self.group = np.asarray(self.group)
            if self.group.shape[0] != n:
                raise ValueError("group has the wrong length")
        if self.features is not None:
            self.features = np.asarray(self.features, dtype=float)
            if self.features.ndim == 1:
                self.features = self.features[:, None]
            if self.features.shape[0] != n:
                raise ValueError("features has the wrong number of rows")
        if self.deployed is not None:
            self.deployed = np.asarray(self.deployed, dtype=float)
            if self.deployed.shape[0] != n:
                raise ValueError("deployed has the wrong length")
        if self.floor is not None:
            self.floor = np.asarray(self.floor, dtype=float)
            if self.floor.shape[0] != n:
                raise ValueError("floor has the wrong length")
            if np.any((self.floor < 0) | (self.floor > 1)) or np.any(self.p < self.floor - 1e-12):
                raise ValueError("floor must lie in [0, 1] and below every propensity")
        if np.any(~self.observed & ~np.isnan(self.y)):
            raise ValueError("the label of an unobserved incident is visible to the calibrator")
        if np.any(self.observed & np.isnan(self.y)):
            raise ValueError("an observed incident has no label")
        yo = self.y[self.observed]
        if np.any((yo != 0) & (yo != 1)):
            raise ValueError("labels must be 0 or 1")
        if np.any((self.p < 0) | (self.p > 1)):
            raise ValueError("propensities must lie in [0, 1]")
        if np.any(self.observed & (self.p <= 0)):
            raise ValueError("an observed incident has propensity 0")

    @property
    def n(self) -> int:
        return int(self.s.shape[0])

    def labeled_positives(self) -> int:
        """Number of observed true incidents."""
        return int(np.sum(self.observed & (self.y == 1)))

    def subset(self, mask: np.ndarray) -> CalibrationSet:
        mask = np.asarray(mask)
        return CalibrationSet(
            s=self.s[mask],
            y=self.y[mask],
            observed=self.observed[mask],
            p=self.p[mask],
            m=None if self.m is None else self.m[mask],
            group=None if self.group is None else self.group[mask],
            features=None if self.features is None else self.features[mask],
            deployed=None if self.deployed is None else self.deployed[mask],
            floor=None if self.floor is None else self.floor[mask],
        )

    def covariates(self) -> np.ndarray:
        """Covariates for density-ratio estimation: ``features`` or ``[s, m]``."""
        if self.features is not None:
            return self.features
        cols = [self.s]
        if self.m is not None:
            cols.append(self.m)
        return np.column_stack(cols)
