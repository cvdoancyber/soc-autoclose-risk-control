"""Group-wise (Mondrian) calibration across tenant groups."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .calset import CalibrationSet
from .weighting import density_ratio_weights


@dataclass
class GroupThreshold:
    """One threshold per tenant group, with a default for unseen groups."""

    by_group: dict
    default: float

    def per_incident(self, group: np.ndarray) -> np.ndarray:
        group = np.asarray(group)
        out = np.full(group.shape[0], self.default, dtype=float)
        for g, tau in self.by_group.items():
            out[group == g] = tau
        return out

    def summary(self) -> float:
        vals = np.array([v for v in self.by_group.values() if np.isfinite(v)])
        return float(np.median(vals)) if vals.size else float(self.default)


def thresholds_per_incident(tau: float | GroupThreshold, group: np.ndarray | None, n: int) -> np.ndarray:
    """Threshold applied to each of ``n`` incidents."""
    if isinstance(tau, GroupThreshold):
        if group is None:
            raise ValueError("group thresholds need group labels")
        return tau.per_incident(group)
    return np.full(n, float(tau))


Selector = Callable[..., float]


def mondrian_thresholds(
    cs: CalibrationSet,
    select: Selector,
    *,
    delta: float,
    n_min: int = 30,
    weighting: bool = False,
    w_max: float = 20.0,
) -> GroupThreshold:
    """Calibrate each tenant group at level ``delta / G``.

    ``select(cs, delta, weights=None, w_max=None)`` returns a threshold. A union
    bound over the ``G`` groups gives the guarantee for all groups at once.

    Without weighting, a group with fewer than ``n_min`` observed true incidents
    uses the smaller of its own threshold and the pooled one. With weighting,
    every group is calibrated on the pooled data reweighted towards the
    group's covariate distribution (weighted conformal, Tibshirani et al., 2019);
    that guarantee is only approximate because the weights are estimated.
    """
    if cs.group is None:
        raise ValueError("Mondrian calibration needs group labels")
    groups = np.unique(cs.group)
    n_groups = max(len(groups), 1)
    pooled = select(cs, delta)
    by_group: dict = {}
    for g in groups:
        mask = cs.group == g
        if weighting:
            weights = density_ratio_weights(cs.covariates(), cs.covariates()[mask], w_max=w_max)
            tau_g = select(cs, delta / n_groups, weights=weights, w_max=w_max)
        else:
            sub = cs.subset(mask)
            tau_g = select(sub, delta / n_groups)
            if sub.labeled_positives() < n_min:
                tau_g = min(tau_g, pooled)
        by_group[g.item() if hasattr(g, "item") else g] = float(tau_g)
    default = min([pooled, *by_group.values()])
    return GroupThreshold(by_group=by_group, default=float(default))
