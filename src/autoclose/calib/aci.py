"""Adaptive adjustment of the calibration target under drift."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ACITarget:
    """Adaptive conformal inference on the target (Gibbs and Candes, 2021).

    After each window the target used for the next calibration moves by
    ``beta_{t+1} = min(beta, max(beta_min, beta_t + gamma (beta - FNR_hat_t)))``,
    where ``FNR_hat_t`` is the design-based estimate of the realised risk of
    the deployed threshold. The target is only ever tightened below ``beta``,
    so the within-window guarantee at ``beta`` is kept.
    """

    beta: float
    gamma: float = 0.01
    beta_min: float = 0.005
    beta_t: float = field(init=False)

    def __post_init__(self) -> None:
        if not 0 < self.beta_min <= self.beta < 1:
            raise ValueError("need 0 < beta_min <= beta < 1")
        self.beta_t = self.beta

    def update(self, fnr_hat: float) -> float:
        if fnr_hat is None or np.isnan(fnr_hat):
            return self.beta_t
        step = self.beta_t + self.gamma * (self.beta - fnr_hat)
        self.beta_t = float(min(self.beta, max(self.beta_min, step)))
        return self.beta_t
