"""Named methods: a calibrator plus an audit design (baselines B0-B3, proposals P1-P4)."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace


@dataclass(frozen=True)
class MethodSpec:
    """How thresholds are recalibrated and how closed incidents are audited.

    calibrator
        ``fixed`` (B0), ``naive`` (B1), ``conformal`` (B2), ``audit_only`` (B3),
        ``rcps`` (P1-P4) or ``oracle``.
    estimator, bound, risk
        Options of the ``rcps`` calibrator.
    audit
        ``uniform`` (rate = audit budget) or ``active`` (Neyman allocation).
    aci_gamma
        Step of adaptive conformal inference on the target (P3); ``None`` = off.
    mondrian, n_groups, n_min, weighting, w_max
        Tenant-group calibration (P4).
    """

    name: str
    calibrator: str
    estimator: str = "ht"
    bound: str = "betting"
    audit: str = "uniform"
    risk: str = "fnr"
    aci_gamma: float | None = None
    aci_beta_min: float = 0.005
    mondrian: bool = False
    n_groups: int = 4
    n_min: int = 30
    weighting: bool = False
    w_max: float = 20.0
    label: str = ""

    def with_overrides(self, **overrides) -> MethodSpec:
        known = {f.name for f in fields(self)}
        unknown = set(overrides) - known
        if unknown:
            raise ValueError(f"unknown method options {sorted(unknown)}")
        return replace(self, **overrides)


METHODS: dict[str, MethodSpec] = {
    "b0": MethodSpec("b0", "fixed", label="B0: fixed threshold set on history"),
    "b1": MethodSpec("b1", "naive", label="B1: naive recalibration on observed labels"),
    "b2": MethodSpec("b2", "conformal", label="B2: dual-threshold conformal on observed labels"),
    "b3": MethodSpec("b3", "audit_only", risk="for", label="B3: audit-only FOR certificate, constant rate"),
    "p1": MethodSpec("p1", "rcps", label="P1: IPW + betting + fixed sequence, uniform audit"),
    "p1_for": MethodSpec("p1_for", "rcps", risk="for", label="P1 run on the FOR (comparison with B3)"),
    "p2": MethodSpec("p2", "rcps", audit="active", label="P2: P1 with active audit"),
    "p2_dr": MethodSpec("p2_dr", "rcps", estimator="dr", audit="active", label="P2-DR: doubly robust"),
    "p3": MethodSpec("p3", "rcps", aci_gamma=0.5, label="P3: sliding window + ACI on the target"),
    "p4": MethodSpec("p4", "rcps", mondrian=True, label="P4: Mondrian by tenant group"),
    "oracle": MethodSpec("oracle", "oracle", label="Oracle: hidden labels of the deployment window"),
}


def get_method(name: str, **overrides) -> MethodSpec:
    try:
        spec = METHODS[name]
    except KeyError as exc:
        raise ValueError(f"unknown method {name!r}; choose from {sorted(METHODS)}") from exc
    return spec.with_overrides(**overrides) if overrides else spec
