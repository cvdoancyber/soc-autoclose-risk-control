"""Chọn threshold bằng fixed-sequence testing (RCPS và Learn then Test).

Rủi ro của "đóng nếu s <= tau" không giảm theo ``tau``. Kiểm định các giả thuyết
``H_k: risk(tau_k) > level`` theo thứ tự ``tau`` tăng dần, mỗi giả thuyết ở mức
``delta``, và dừng ở giả thuyết đầu tiên không bác bỏ được, sẽ giữ xác suất kết
luận sai một threshold không an toàn là an toàn ở mức ``delta`` mà không cần chia
``delta`` cho grid (Bates và cộng sự, 2021; Angelopoulos và cộng sự, 2025).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .bounds import BOUND_TESTS
from .calset import CalibrationSet
from .estimators import (
    linear_terms,
    proxy_dr,
    proxy_ht,
    proxy_range,
    term_range,
    to_unit_interval,
)

NO_AUTOCLOSE = -np.inf
"""Threshold không đóng gì; trả về khi không ứng viên nào được chứng nhận."""


def score_grid(s: np.ndarray, size: int = 200) -> np.ndarray:
    """Threshold ứng viên: ``size`` phân vị của score (không dùng label)."""
    s = np.asarray(s, dtype=float)
    if s.size == 0:
        return np.empty(0)
    return np.unique(np.quantile(s, np.linspace(0.0, 1.0, int(size))))


def fixed_sequence(taus: np.ndarray, is_safe: Callable[[float], bool]) -> tuple[float, int]:
    """Đi lên grid đã sắp xếp và dừng ở threshold đầu tiên không được chứng nhận.

    Trả về threshold được chứng nhận cuối cùng (``NO_AUTOCLOSE`` nếu không có) và
    số threshold được chứng nhận.
    """
    tau_hat, n_safe = NO_AUTOCLOSE, 0
    for tau in np.sort(np.asarray(taus, dtype=float)):
        if not is_safe(float(tau)):
            break
        tau_hat, n_safe = float(tau), n_safe + 1
    return tau_hat, n_safe


def rcps_threshold(
    cs: CalibrationSet,
    *,
    level: float,
    delta: float,
    pi_floor: float | np.ndarray | None = None,
    bound: str = "betting",
    estimator: str = "ht",
    risk: str = "fnr",
    grid: np.ndarray | None = None,
    grid_size: int = 200,
    weights: np.ndarray | None = None,
    w_max: float | None = None,
    procedure: str = "auto",
    min_region: int | None = None,
) -> float:
    """Threshold lớn nhất có rủi ro được chứng nhận không vượt ``level``.

    Parameters
    ----------
    cs
        Dữ liệu calibration (label ẩn đã được che).
    level
        Target ``beta`` cho FNR, hoặc ``alpha`` cho FOR.
    delta
        Xác suất sai của chứng nhận.
    pi_floor
        Cận dưới của propensity, xác định miền giá trị của các số hạng: một hằng
        số cho mọi incident, hoặc một giá trị cho mỗi incident, mỗi giá trị do
        audit design cố định trước khi incident đó đến. ``None`` thì dùng
        ``cs.floor``. Floor theo từng incident cho mỗi số hạng miền giá trị riêng,
        giữ nguyên sức nặng của bằng chứng từ các incident được quyết định dưới
        một design rộng rãi (warm-up, window không đóng gì). Floor bằng 0 (incident
        bị đóng không bao giờ có thể được audit) làm rủi ro không định danh được
        và không có gì được chứng nhận.
    bound
        ``"hoeffding"``, ``"eb"`` hoặc ``"betting"``.
    estimator
        ``"ht"`` (Horvitz-Thompson) hoặc ``"dr"`` (doubly robust, cần ``cs.m``).
    risk
        ``"fnr"`` hoặc ``"for"``.
    weights, w_max
        Density-ratio weights tùy chọn trong ``[0, w_max]`` (covariate shift giữa
        các tenant). Khi đó bảo đảm chỉ đúng trong chừng mực trọng số chính xác.
    procedure
        ``"fixed_sequence"`` (mặc định) cần rủi ro không giảm theo ``tau``: đúng
        với FNR, và với FOR khi xác suất là incident thật tăng theo score.
        ``"bonferroni"`` kiểm định mọi điểm của grid ở mức ``delta / K`` và giữ
        điểm lớn nhất được chứng nhận; không cần tính đơn điệu nhưng bảo thủ.
    min_region
        Fixed sequence bắt đầu từ ứng viên đầu tiên có vùng ``{s <= tau}`` chứa ít
        nhất số incident này (không dùng label). FOR gần như không có bằng chứng
        khi ``tau`` rất nhỏ, nên mặc định là 1000; FNR dùng mọi incident ở mọi
        ``tau`` và bắt đầu từ 0.
    """
    if cs.n == 0:
        return NO_AUTOCLOSE
    if pi_floor is None:
        if cs.floor is None:
            raise ValueError("cần pi_floor hoặc một calibration set có floor")
        pi_floor = cs.floor
    floor = np.asarray(pi_floor, dtype=float)
    if np.any(cs.p < floor - 1e-12):
        raise ValueError("có propensity nhỏ hơn pi_floor; chứng nhận sẽ không hợp lệ")
    if np.any(floor <= 0):
        return NO_AUTOCLOSE  # có incident bị đóng không bao giờ được audit (M3)
    if estimator == "ht":
        u = proxy_ht(cs.y, cs.observed, cs.p)
    elif estimator == "dr":
        if cs.m is None:
            raise ValueError("estimator doubly robust cần xác suất mô hình m")
        u = proxy_dr(cs.y, cs.observed, cs.p, cs.m)
    else:
        raise ValueError(f"estimator không hợp lệ {estimator!r}")
    u_lo, u_hi = proxy_range(estimator, floor if floor.ndim else float(floor))
    lo, hi = term_range(u_lo, u_hi, risk, level)
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        if w_max is None:
            raise ValueError("w_max phải là hằng số cố định từ trước")
        weights = np.clip(weights, 0.0, w_max)
        lo, hi = lo * w_max, hi * w_max
    try:
        test = BOUND_TESTS[bound]
    except KeyError as exc:
        raise ValueError(f"bound không hợp lệ {bound!r}") from exc
    taus = score_grid(cs.s, grid_size) if grid is None else np.asarray(grid, dtype=float)

    if procedure == "auto":
        procedure = "fixed_sequence"
    if procedure not in ("fixed_sequence", "bonferroni"):
        raise ValueError(f"procedure không hợp lệ {procedure!r}")
    if min_region is None:
        min_region = 0 if risk == "fnr" else 1000
    if min_region > 0 and taus.size:
        region = np.searchsorted(np.sort(cs.s), taus, side="right")
        taus = taus[region >= min_region]
    delta_k = delta if procedure == "fixed_sequence" else delta / max(len(taus), 1)

    def is_safe(tau: float) -> bool:
        z = linear_terms(u, cs.s, tau, risk, level)
        if weights is not None:
            z = z * weights
        w, c = to_unit_interval(z, lo, hi)
        return test(w, c, delta_k)

    if procedure == "fixed_sequence":
        tau_hat, _ = fixed_sequence(taus, is_safe)
        return tau_hat
    certified = [float(tau) for tau in taus if is_safe(float(tau))]
    return max(certified) if certified else NO_AUTOCLOSE
