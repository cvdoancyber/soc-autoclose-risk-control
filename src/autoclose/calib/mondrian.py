"""Calibration theo nhóm (Mondrian) trên các nhóm tenant."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .calset import CalibrationSet
from .weighting import density_ratio_weights


@dataclass
class GroupThreshold:
    """Một threshold cho mỗi nhóm tenant, kèm giá trị mặc định cho nhóm chưa thấy."""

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
    """Threshold áp cho từng incident trong ``n`` incident."""
    if isinstance(tau, GroupThreshold):
        if group is None:
            raise ValueError("threshold theo nhóm cần nhãn nhóm")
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
    """Calibrate từng nhóm tenant ở mức ``delta / G``.

    ``select(cs, delta, weights=None, w_max=None)`` trả về một threshold. Union
    bound trên ``G`` nhóm cho bảo đảm đồng thời với mọi nhóm.

    Khi không đánh trọng số, nhóm có ít hơn ``n_min`` incident thật quan sát được
    dùng giá trị nhỏ hơn giữa threshold của chính nó và threshold gộp. Khi có đánh
    trọng số, mọi nhóm được calibrate trên dữ liệu gộp đã đánh trọng số về phía
    phân phối covariate của nhóm (weighted conformal, Tibshirani và cộng sự, 2019);
    bảo đảm này chỉ gần đúng vì trọng số là ước lượng.
    """
    if cs.group is None:
        raise ValueError("Mondrian calibration cần nhãn nhóm")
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
