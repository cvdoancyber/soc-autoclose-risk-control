"""Mô phỏng closed loop: quyết định, audit, chờ label, recalibrate, lặp lại.

Bộ mô phỏng phát lại một incident stream theo thứ tự thời gian:

1. warm-up (giai đoạn S2): triển khai threshold lịch sử ``b0_tau`` với audit
   đồng đều ở tỷ lệ ``q0``;
2. ở đầu S3 và sau mỗi window dài ``window_hours``, dựng calibration set từ các
   incident đã được quyết định cách đây ít nhất ``L_max`` giờ (lượng dữ liệu
   của ``k_windows`` window gần nhất), che mọi label chưa quan sát được, và để
   phương pháp chọn threshold kế tiếp;
3. triển khai nó cho window kế tiếp: đóng ``s <= tau``, audit các incident bị
   đóng với xác suất cố định trước window, sinh label delay.

Label ẩn chỉ được dùng bởi mã đánh giá trong ``_window_record``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from ..calib import (
    NO_AUTOCLOSE,
    ACITarget,
    CalibrationSet,
    GroupThreshold,
    audit_only_threshold,
    conformal_threshold,
    mondrian_thresholds,
    naive_threshold,
    oracle_threshold,
    proxy_ht,
    rcps_threshold,
    thresholds_per_incident,
)
from .audit import AuditDesign
from .capacity import CapacityTracker
from .delays import DelayModel
from .methods import MethodSpec
from .stream import validate_stream, volume_groups


@dataclass
class SimSettings:
    """Tham số của một lần triển khai mô phỏng (giá trị mặc định theo kế hoạch nghiên cứu)."""

    beta: float = 0.05
    delta: float = 0.10
    window_hours: float = 24.0
    k_windows: int = 3
    pi_min: float = 0.01
    pi_min_ratio: float | None = None
    budget: float = 0.02
    q0: float = 0.05
    grid_size: int = 200
    for_level: float | None = None
    capacity_rate: float | None = None
    eval_groups: int | None = None
    delays: DelayModel = field(default_factory=DelayModel)

    def __post_init__(self) -> None:
        if isinstance(self.delays, dict):
            self.delays = DelayModel.from_dict(self.delays)
        if self.pi_min_ratio is not None and self.budget > 0:
            # floor của design chủ động theo tỷ lệ budget (pi_min = ratio * budget)
            if not 0 < self.pi_min_ratio <= 1:
                raise ValueError("pi_min_ratio phải nằm trong (0, 1]")
            self.pi_min = self.pi_min_ratio * self.budget
        if not 0 < self.beta < 1 or not 0 < self.delta < 1:
            raise ValueError("beta và delta phải nằm trong (0, 1)")
        if self.budget < 0 or self.q0 <= 0 or self.pi_min <= 0:
            raise ValueError("audit rate phải dương (budget có thể bằng 0)")

    @classmethod
    def from_dict(cls, d: dict | None) -> SimSettings:
        return cls(**(d or {}))

    def to_dict(self) -> dict:
        return asdict(self)


def simulate(
    stream: pd.DataFrame,
    method: MethodSpec,
    settings: SimSettings,
    *,
    b0_tau: float,
    risk_model=None,
) -> pd.DataFrame:
    """Chạy một stream với một phương pháp; trả về một dòng chỉ số cho mỗi window của S3.

    Parameters
    ----------
    stream
        Incident stream chuẩn (xem ``validate_stream``) có common random numbers
        ``u_audit`` và ``z_delay``.
    method
        Calibrator và audit design.
    settings
        Tham số mô phỏng.
    b0_tau
        Threshold lịch sử chọn trên dữ liệu S1 có label đầy đủ (dùng cho B0 và
        trong warm-up).
    risk_model
        Đối tượng tùy chọn có ``bind(df)`` trả về một đối tượng có
        ``fnr(indices, thresholds)``, cho FNR kỳ vọng chính xác (dữ liệu tổng hợp).
        Nếu không có, phần đánh giá dùng FNR thực nghiệm trên label ẩn.
    """
    validate_stream(stream)
    for col in ("u_audit", "z_delay"):
        if col not in stream.columns:
            raise ValueError("stream cần common random numbers; hãy gọi add_common_random_numbers")
    st = settings
    sim = stream[stream["phase"].isin(["S2", "S3"])].sort_values("t", kind="mergesort")
    sim = sim.reset_index(drop=True)
    if not (sim["phase"] == "S3").any():
        return pd.DataFrame()
    t = sim["t"].to_numpy(dtype=float)
    s = sim["s"].to_numpy(dtype=float)
    m = sim["m"].to_numpy(dtype=float)
    y = sim["y"].to_numpy(dtype=float)
    u_audit = sim["u_audit"].to_numpy(dtype=float)
    z_delay = sim["z_delay"].to_numpy(dtype=float)
    in_s3 = (sim["phase"] == "S3").to_numpy()
    n = len(sim)
    group = volume_groups(stream, sim["org"], method.n_groups) if method.mondrian else None
    # khi được đặt, nhóm đánh giá dùng chung cho mọi phương pháp để chỉ số nhóm xấu nhất so sánh được
    eval_group = volume_groups(stream, sim["org"], st.eval_groups) if st.eval_groups else group
    risk = risk_model.bind(sim) if risk_model is not None else None

    decided = np.zeros(n, dtype=bool)
    closed = np.zeros(n, dtype=bool)
    audited = np.zeros(n, dtype=bool)
    p = np.ones(n, dtype=float)
    thr_dep = np.full(n, np.nan)
    floor = np.ones(n, dtype=float)
    label_time = np.full(n, np.inf)
    l_max = st.delays.l_max()
    for_level = st.for_level if st.for_level is not None else _historical_for(stream, b0_tau)
    W = float(st.window_hours)

    def deploy(mask: np.ndarray, thr: np.ndarray, design: AuditDesign) -> None:
        ii = np.flatnonzero(mask)
        c = s[ii] <= thr
        pi = design.probabilities(m[ii])
        a = c & (u_audit[ii] < pi)
        observed = ~c | a
        closed[ii], audited[ii], decided[ii] = c, a, True
        thr_dep[ii] = thr
        p[ii] = np.where(c, pi, 1.0)
        # floor của design, cố định trước window: bằng 1 nếu threshold không đóng gì
        floor[ii] = 1.0 if np.all(np.isneginf(thr)) else design.floor()
        delay = st.delays.sample(z_delay[ii], a)
        label_time[ii] = np.where(observed, t[ii] + delay, np.inf)

    def calibration_set(T: float) -> tuple[np.ndarray, CalibrationSet]:
        mask = decided & (t <= T - l_max) & (t > T - l_max - st.k_windows * W)
        idx = np.flatnonzero(mask)
        observed = (~closed[idx] | audited[idx]) & (label_time[idx] <= T)
        cs = CalibrationSet(
            s=s[idx],
            y=np.where(observed, y[idx], np.nan),
            observed=observed,
            p=p[idx],
            m=m[idx],
            group=None if group is None else group[idx],
            deployed=thr_dep[idx],
            floor=floor[idx],
        )
        return idx, cs

    def select(cs: CalibrationSet, delta: float, level: float, weights=None, w_max=None) -> float:
        lvl = for_level if method.risk == "for" else level
        return rcps_threshold(
            cs,
            level=lvl,
            delta=delta,
            pi_floor=None,  # floor theo từng incident, ghi lại tại thời điểm quyết định
            bound=method.bound,
            estimator=method.estimator,
            risk=method.risk,
            grid_size=st.grid_size,
            weights=weights,
            w_max=w_max,
        )

    def calibrate(cs: CalibrationSet, level: float):
        kind = method.calibrator
        if kind == "fixed":
            return b0_tau
        if cs.n == 0:
            return NO_AUTOCLOSE
        if kind == "naive":
            return naive_threshold(cs, level, st.grid_size)
        if kind == "conformal":
            return conformal_threshold(cs, level)
        if kind == "audit_only":
            if st.budget <= 0:
                return NO_AUTOCLOSE
            return audit_only_threshold(cs, for_level, st.delta, st.grid_size, method.bound)
        if kind == "rcps":
            if st.budget <= 0:
                return NO_AUTOCLOSE  # không có kế hoạch audit: rủi ro không định danh được (M3)
            if method.mondrian:
                return mondrian_thresholds(
                    cs,
                    lambda sub, d, weights=None, w_max=None: select(sub, d, level, weights, w_max),
                    delta=st.delta,
                    n_min=method.n_min,
                    weighting=method.weighting,
                    w_max=method.w_max,
                )
            return select(cs, st.delta, level)
        raise ValueError(f"calibrator không hợp lệ {kind!r}")

    def audit_design(T: float, tau) -> AuditDesign:
        if method.audit == "uniform" or st.budget <= 0:
            return AuditDesign.uniform(st.budget)
        ref = np.flatnonzero(decided & (t >= T - W) & (t < T))
        thr = thresholds_per_incident(tau, None if group is None else group[ref], ref.size)
        return AuditDesign.fit_active(m[ref][s[ref] <= thr], st.budget, st.pi_min, method.estimator)

    # 1. warm-up trên S2 với threshold lịch sử và audit đồng đều ở q0
    T0 = float(t[in_s3].min())
    deploy(~in_s3, np.full(int((~in_s3).sum()), b0_tau), AuditDesign.uniform(st.q0))

    aci = ACITarget(st.beta, method.aci_gamma, method.aci_beta_min) if method.aci_gamma else None
    level = st.beta
    cal_idx, cs = calibration_set(T0)
    tau = calibrate(cs, level) if method.calibrator != "oracle" else np.inf
    design = audit_design(T0, tau)
    capacity = CapacityTracker(st.capacity_rate)

    records = []
    n_windows = int(np.ceil((t.max() - T0) / W + 1e-12)) or 1
    for w in range(n_windows):
        Ta, Tb = T0 + w * W, T0 + (w + 1) * W
        win = in_s3 & (t >= Ta) & (t < Tb)
        if not win.any():
            continue
        if method.calibrator == "oracle":
            tau = oracle_threshold(s[win], y[win], st.beta)
            design = AuditDesign.uniform(st.budget)
        ii = np.flatnonzero(win)
        thr = thresholds_per_incident(tau, None if group is None else group[ii], ii.size)
        deploy(win, thr, design)
        rec = _window_record(
            w,
            Ta,
            ii,
            thr,
            tau,
            level,
            cal_idx,
            cs,
            s,
            y,
            closed,
            audited,
            group,
            eval_group,
            risk,
            st,
            method,
            for_level,
        )
        rec["backlog"] = capacity.update(ii.size, rec["n_escalated"] + rec["n_audited"])
        records.append(rec)

        cal_idx, cs = calibration_set(Tb)
        if aci is not None and cs.n > 0:
            # rủi ro thực tế của các threshold đã triển khai trên window matured gần nhất
            recent = t[cal_idx] > Tb - l_max - W
            level = aci.update(_realised_fnr(cs.subset(recent)))
        if method.calibrator != "oracle":
            tau = calibrate(cs, level)
            design = audit_design(Tb, tau)

    out = pd.DataFrame.from_records(records)
    out.insert(0, "method", method.name)
    return out


def _historical_for(stream: pd.DataFrame, b0_tau: float) -> float:
    """FOR của threshold lịch sử trên S1: mức FOR tương ứng với ``beta``."""
    s1 = stream[stream["phase"] == "S1"]
    closed = s1["s"].to_numpy() <= b0_tau
    if not closed.any():
        return 0.0
    return float(s1["y"].to_numpy()[closed].mean())


def _realised_fnr(cs: CalibrationSet) -> float:
    """Ước lượng theo thiết kế (Hájek) của FNR của các threshold đã được triển khai."""
    if cs.n == 0:
        return float("nan")
    u = proxy_ht(cs.y, cs.observed, cs.p)
    den = u.sum()
    if den <= 0:
        return float("nan")
    return float(u[cs.s <= cs.deployed].sum() / den)


def _fnr(idx: np.ndarray, thr: np.ndarray, s: np.ndarray, y: np.ndarray, risk) -> tuple[float, float]:
    """(rủi ro chính xác hoặc thực nghiệm, rủi ro thực nghiệm) của threshold theo từng incident trên ``idx``."""
    yy = y[idx]
    n_pos = yy.sum()
    emp = float(((s[idx] <= thr) & (yy == 1)).sum() / n_pos) if n_pos > 0 else float("nan")
    exact = float(risk.fnr(idx, thr)) if risk is not None else emp
    return exact, emp


def _for(idx: np.ndarray, thr: np.ndarray, s: np.ndarray, y: np.ndarray, risk) -> float:
    """False-omission rate chính xác (tổng hợp) hoặc thực nghiệm của threshold theo từng incident trên ``idx``."""
    if risk is not None:
        return float(risk.for_rate(idx, thr))
    c = s[idx] <= thr
    return float(y[idx][c].mean()) if c.any() else 0.0


def _window_record(
    w,
    Ta,
    ii,
    thr,
    tau,
    level,
    cal_idx,
    cs,
    s,
    y,
    closed,
    audited,
    group,
    eval_group,
    risk,
    st,
    method,
    for_level=None,
) -> dict:
    yw, cw, aw = y[ii], closed[ii], audited[ii]
    n, n_true = ii.size, int(yw.sum())
    n_closed, n_audited = int(cw.sum()), int(aw.sum())
    risk_dep, fnr_dep = _fnr(ii, thr, s, y, risk)
    tau_oracle = oracle_threshold(s[ii], yw, st.beta)
    automation = n_closed / n
    automation_oracle = float(np.mean(s[ii] <= tau_oracle))
    rec = {
        "window": w,
        "t_start": Ta,
        "tau": tau.summary() if isinstance(tau, GroupThreshold) else float(tau),
        "level": level,
        "n": n,
        "n_true": n_true,
        "n_closed": n_closed,
        "n_escalated": n - n_closed,
        "n_audited": n_audited,
        "audit_rate": n_audited / n_closed if n_closed else 0.0,
        "automation": automation,
        "automation_oracle": automation_oracle,
        "rel_automation": automation / automation_oracle if automation_oracle > 0 else np.nan,
        "fnr_dep": fnr_dep,
        "risk_dep": risk_dep,
        "viol_dep": bool(risk_dep > st.beta),
        "for_dep": float((cw & (yw == 1)).sum() / n_closed) if n_closed else 0.0,
        "missed_per_1000": 1000.0 * float((cw & (yw == 1) & ~aw).sum()) / n,
        "load_per_day": (n - n_closed + n_audited) / (st.window_hours / 24.0),
        "n_cal": int(cal_idx.size),
        "n_cal_labeled_pos": cs.labeled_positives(),
    }
    if method.calibrator != "oracle" and cal_idx.size:
        thr_cal = thresholds_per_incident(tau, None if group is None else group[cal_idx], cal_idx.size)
        risk_in, fnr_in = _fnr(cal_idx, thr_cal, s, y, risk)
        rec.update(risk_in=risk_in, fnr_in=fnr_in, viol_in=bool(risk_in > st.beta))
        u = proxy_ht(cs.y, cs.observed, cs.p)
        rec["fnr_hajek_in"] = float(u[cs.s <= thr_cal].sum() / u.sum()) if u.sum() > 0 else np.nan
        if method.risk == "for" and for_level is not None:
            for_in = _for(cal_idx, thr_cal, s, y, risk)
            rec.update(for_level=for_level, for_in=for_in, viol_for_in=bool(for_in > for_level))
        if eval_group is not None:
            gcal = eval_group[cal_idx]
            per_group = np.array([_fnr(cal_idx[gcal == g], thr_cal[gcal == g], s, y, risk)[0] for g in np.unique(gcal)])
            worst = float(np.nanmax(per_group)) if np.isfinite(per_group).any() else np.nan
            rec.update(worst_group_risk_in=worst, worst_group_viol_in=bool(worst > st.beta))
    else:
        rec.update(risk_in=np.nan, fnr_in=np.nan, viol_in=False)
    return rec
