"""Các quy tắc chọn threshold dùng làm baseline và oracle."""

from __future__ import annotations

import numpy as np

from .bounds import BOUND_TESTS
from .calset import CalibrationSet
from .estimators import fnr_naive
from .select import NO_AUTOCLOSE, score_grid


def oracle_threshold(s: np.ndarray, y: np.ndarray, beta: float) -> float:
    """Threshold lớn nhất có FNR thực nghiệm không vượt ``beta`` trên label đầy đủ.

    Giá trị trả về đóng đúng các incident có score nhỏ hơn hẳn score dương nhỏ thứ
    ``(k + 1)``, với ``k = floor(beta * n_pos)``. ``+inf`` nghĩa là có thể đóng tất cả.
    """
    s = np.asarray(s, dtype=float)
    pos = np.sort(s[np.asarray(y) == 1])
    if pos.size == 0:
        return np.inf
    k = int(np.floor(beta * pos.size + 1e-12))
    if k >= pos.size:
        return np.inf
    return float(np.nextafter(pos[k], -np.inf))


def fixed_threshold_from_labels(s: np.ndarray, y: np.ndarray, beta: float) -> float:
    """Baseline B0: threshold đặt một lần trên lịch sử có label đầy đủ sao cho FNR = beta."""
    return oracle_threshold(s, y, beta)


def naive_threshold(cs: CalibrationSet, beta: float, grid_size: int = 200) -> float:
    """Baseline B1: recalibrate trên label quan sát được như thể chúng là mẫu ngẫu nhiên.

    Incident bị đóng mà không được audit thì không có label, nên các incident thật
    bị policy bỏ sót phần lớn biến mất khỏi mẫu và FNR bị ước lượng thấp.
    """
    taus = score_grid(cs.s, grid_size)
    if taus.size == 0:
        return NO_AUTOCLOSE
    fnr = fnr_naive(cs.s, cs.y, cs.observed, taus)
    ok = taus[fnr <= beta]
    return float(ok.max()) if ok.size else NO_AUTOCLOSE


def conformal_threshold(cs: CalibrationSet, beta: float) -> float:
    """Baseline B2: threshold dưới (auto-close) của split conformal deferral.

    Với ``n`` score calibration exchangeable của incident thật và
    ``k = floor((n + 1) * beta)``, đóng các score nhỏ hơn hẳn score nhỏ thứ ``k``
    sẽ bỏ sót một incident thật mới với xác suất không quá ``k / (n + 1) <= beta``.
    Bảo đảm này cần incident thật có label đầy đủ và exchangeable; ở đây các mẫu
    dương cho calibration chỉ gồm các incident quan sát được.
    """
    pos = np.sort(cs.s[cs.observed & (cs.y == 1)])
    k = int(np.floor((pos.size + 1) * beta + 1e-12))
    if k < 1:
        return NO_AUTOCLOSE
    return float(np.nextafter(pos[k - 1], -np.inf))


def audit_only_threshold(
    cs: CalibrationSet,
    alpha: float,
    delta: float,
    grid_size: int = 200,
    bound: str = "betting",
    min_audited: int = 100,
) -> float:
    """Baseline B3: chứng nhận false omission rate chỉ từ mẫu audit.

    Hiện thực lại trong bối cảnh SOC ý tưởng cho phép tự động hóa dựa trên các
    audit mới rút với tỷ lệ hằng. Với một ``tau`` ứng viên, lấy các incident được
    quyết định khi threshold có hiệu lực ít nhất bằng ``tau``: mọi incident có
    ``s <= tau`` trong số đó đều bị đóng, nên các incident được audit tạo thành một
    mẫu ngẫu nhiên đều của vùng đó và label của chúng là Bernoulli với trung bình
    ``FOR(tau)``. Một test martingale kiểm tra ``FOR(tau) <= alpha``. Bỏ qua các ứng
    viên có ít hơn ``min_audited`` mẫu như vậy (một bộ lọc không dùng label); các
    ứng viên còn lại được kiểm định theo thứ tự tăng dần và dừng ở lần thất bại đầu
    tiên, hợp lệ khi FOR không giảm theo ``tau``. Bằng chứng chỉ từ audit có thể giữ
    nguyên hoặc thu hẹp vùng tự động hóa, không bao giờ mở rộng được, và một khi
    tự động hóa đã bị thu hồi trong toàn bộ thời gian calibration thì không còn bằng
    chứng mới nào đến.
    """
    if cs.deployed is None:
        raise ValueError("baseline chỉ dựa trên audit cần các threshold đã triển khai")
    if cs.n == 0:
        return NO_AUTOCLOSE
    finite = cs.deployed[np.isfinite(cs.deployed) | (cs.deployed == np.inf)]
    if finite.size == 0 or finite.max() == -np.inf:
        return NO_AUTOCLOSE
    audited = cs.observed & (cs.s <= cs.deployed)
    taus = score_grid(cs.s, grid_size)
    taus = taus[taus <= finite.max()]
    test = BOUND_TESTS[bound]
    best = NO_AUTOCLOSE
    for tau in taus:
        sample = audited & (cs.deployed >= tau) & (cs.s <= tau)
        if sample.sum() < min_audited:
            continue
        if not test(cs.y[sample], alpha, delta):
            break
        best = float(tau)
    return best
