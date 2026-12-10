"""Các phương pháp có tên: một calibrator cộng một audit design (baseline B0-B3, đề xuất P1-P4)."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace


@dataclass(frozen=True)
class MethodSpec:
    """Cách recalibrate threshold và cách audit các incident bị đóng.

    calibrator
        ``fixed`` (B0), ``naive`` (B1), ``conformal`` (B2), ``audit_only`` (B3),
        ``rcps`` (P1-P4) hoặc ``oracle``.
    estimator, bound, risk
        Tùy chọn của calibrator ``rcps``.
    audit
        ``uniform`` (rate = audit budget) hoặc ``active`` (Neyman allocation).
    aci_gamma
        Bước của adaptive conformal inference trên target (P3); ``None`` = tắt.
    mondrian, n_groups, n_min, weighting, w_max
        Calibration theo nhóm tenant (P4).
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
            raise ValueError(f"tùy chọn phương pháp không hợp lệ {sorted(unknown)}")
        return replace(self, **overrides)


METHODS: dict[str, MethodSpec] = {
    "b0": MethodSpec("b0", "fixed", label="B0: threshold cố định đặt trên lịch sử"),
    "b1": MethodSpec("b1", "naive", label="B1: recalibration ngây thơ trên label quan sát được"),
    "b2": MethodSpec("b2", "conformal", label="B2: conformal hai threshold trên label quan sát được"),
    "b3": MethodSpec("b3", "audit_only", risk="for", label="B3: chứng nhận FOR chỉ từ audit, audit rate hằng"),
    "p1": MethodSpec("p1", "rcps", label="P1: IPW + betting + fixed sequence, audit đồng đều"),
    "p1_for": MethodSpec("p1_for", "rcps", risk="for", label="P1 chạy trên FOR (để so với B3)"),
    "p2": MethodSpec("p2", "rcps", audit="active", label="P2: P1 với audit chủ động"),
    "p2_dr": MethodSpec("p2_dr", "rcps", estimator="dr", audit="active", label="P2-DR: doubly robust"),
    "p3": MethodSpec("p3", "rcps", aci_gamma=0.5, label="P3: sliding window + ACI trên target"),
    "p4": MethodSpec("p4", "rcps", mondrian=True, label="P4: Mondrian theo nhóm tenant"),
    "oracle": MethodSpec("oracle", "oracle", label="Oracle: label ẩn của window triển khai"),
}


def get_method(name: str, **overrides) -> MethodSpec:
    try:
        spec = METHODS[name]
    except KeyError as exc:
        raise ValueError(f"phương pháp không hợp lệ {name!r}; chọn trong {sorted(METHODS)}") from exc
    return spec.with_overrides(**overrides) if overrides else spec
