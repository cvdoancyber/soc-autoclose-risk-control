r"""Estimator theo thiết kế (design-based) cho rủi ro auto-close khi label bị chọn lọc.

Ký hiệu (xem ``docs/method.md``)
--------------------------------
Với incident :math:`i` có score :math:`s_i` và label :math:`Y_i`:

* :math:`O_i = 1` nếu label quan sát được (được escalate, hoặc bị đóng và được
  audit) và đã matured tại thời điểm calibration;
* :math:`p_i = P(O_i = 1 \mid X_i, \text{past})` biết trước theo thiết kế;
* :math:`u_i` là proxy không chệch của :math:`Y_i` khi biết :math:`X_i`:

  - Horvitz-Thompson (HT): :math:`u_i = O_i Y_i / p_i`;
  - doubly robust (DR): :math:`u_i = m(X_i) + O_i (Y_i - m(X_i)) / p_i`,
    không chệch với mọi :math:`m` cố định trước window.

Hỗ trợ hai loại rủi ro cho policy "đóng nếu :math:`s \le \tau`":

* false negative rate (FNR), :math:`R(\tau) = P(s \le \tau \mid Y = 1)`, với
  :math:`R(\tau) \le \beta \iff E[Y(1\{s \le \tau\} - \beta)] \le 0`;
* false omission rate (FOR), :math:`P(Y = 1 \mid s \le \tau)`, với
  :math:`\mathrm{FOR}(\tau) \le \alpha \iff E[1\{s \le \tau\}(Y - \alpha)] \le 0`.

Thay :math:`Y_i` bằng :math:`u_i` cho các số hạng bị chặn :math:`z_i(\tau)` có
trung bình cùng dấu với ràng buộc, nên một bound một phía cho một trung bình duy
nhất quyết định :math:`\tau` có an toàn hay không.
"""

from __future__ import annotations

import numpy as np

RISKS = ("fnr", "for")
ESTIMATORS = ("ht", "dr")


def proxy_ht(y: np.ndarray, observed: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Proxy Horvitz-Thompson ``O_i Y_i / p_i`` (bằng 0 khi label chưa quan sát được)."""
    y = np.asarray(y, dtype=float)
    observed = np.asarray(observed, dtype=bool)
    p = np.asarray(p, dtype=float)
    out = np.zeros(y.shape[0], dtype=float)
    out[observed] = y[observed] / p[observed]
    return out


def proxy_dr(y: np.ndarray, observed: np.ndarray, p: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Proxy doubly robust ``m_i + O_i (Y_i - m_i) / p_i``."""
    y = np.asarray(y, dtype=float)
    observed = np.asarray(observed, dtype=bool)
    p = np.asarray(p, dtype=float)
    out = np.asarray(m, dtype=float).copy()
    out[observed] += (y[observed] - out[observed]) / p[observed]
    return out


def proxy_range(estimator: str, pi_floor):
    """Miền giá trị tất định ``[u_lo, u_hi]`` của proxy khi ``p_i >= pi_floor``.

    HT: ``u`` bằng 0 hoặc ``1/p`` với ``p >= pi_floor``.
    DR: với ``m`` trong [0, 1], ``u`` nằm trong ``[-(1/pi_floor - 1), 1/pi_floor]``.
    ``pi_floor`` có thể là một hằng số hoặc một giá trị cho mỗi đơn vị (floor của
    mỗi đơn vị phải được cố định trước khi đơn vị đó được quan sát).
    """
    f = np.asarray(pi_floor, dtype=float)
    if np.any(~((f > 0) & (f <= 1))):
        raise ValueError("pi_floor phải nằm trong (0, 1]")
    if estimator == "ht":
        lo, hi = np.zeros_like(f), 1.0 / f
    elif estimator == "dr":
        lo, hi = -(1.0 / f - 1.0), 1.0 / f
    else:
        raise ValueError(f"estimator không hợp lệ {estimator!r}")
    if f.ndim == 0:
        return float(lo), float(hi)
    return lo, hi


def linear_terms(u: np.ndarray, s: np.ndarray, tau: float, risk: str, level: float) -> np.ndarray:
    """Các số hạng ``z_i(tau)`` có trung bình ``<= 0`` đúng khi rủi ro ``<= level``."""
    closed = (np.asarray(s) <= tau).astype(float)
    u = np.asarray(u, dtype=float)
    if risk == "fnr":
        return u * (closed - level)
    if risk == "for":
        return closed * (u - level)
    raise ValueError(f"loại rủi ro không hợp lệ {risk!r}")


def term_range(u_lo, u_hi, risk: str, level: float):
    """Miền ``[lo, hi]`` của ``z_i(tau)`` suy ra từ miền của proxy; ``lo <= 0 <= hi``.

    Tính theo từng phần tử khi miền của proxy cho theo từng đơn vị.
    """
    u_lo, u_hi = np.asarray(u_lo, dtype=float), np.asarray(u_hi, dtype=float)
    if risk == "fnr":
        cands = [u_lo * (1 - level), -u_lo * level, u_hi * (1 - level), -u_hi * level]
    elif risk == "for":
        cands = [np.zeros_like(u_lo), u_lo - level, u_hi - level]
    else:
        raise ValueError(f"loại rủi ro không hợp lệ {risk!r}")
    lo = np.minimum(np.minimum.reduce(cands), 0.0)
    hi = np.maximum(np.maximum.reduce(cands), 0.0)
    if lo.ndim == 0:
        return float(lo), float(hi)
    return lo, hi


def to_unit_interval(z: np.ndarray, lo, hi):
    """Ánh xạ ``z`` từ ``[lo, hi]`` sang ``[0, 1]``; trả về ảnh ``c`` của 0.

    ``lo`` và ``hi`` có thể là hằng số hoặc một giá trị cho mỗi đơn vị. Với miền
    hằng, ``mean(z) <= 0`` trở thành ``mean(w) <= c``; với miền theo từng đơn vị,
    mỗi đơn vị có ``c_i`` riêng và ``E[z_i] <= 0`` trở thành ``E[w_i] <= c_i``.
    """
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    if np.any(~(hi > lo)):
        raise ValueError("miền giá trị rỗng")
    w = (np.asarray(z, dtype=float) - lo) / (hi - lo)
    np.clip(w, 0.0, 1.0, out=w)  # chỉ để chặn sai số làm tròn
    c = (0.0 - lo) / (hi - lo)
    return w, (float(c) if c.ndim == 0 else c)


def fnr_hajek(s: np.ndarray, u_ht: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Ước lượng tỷ số (Hájek) của đường FNR từ trọng số HT; chỉ dùng để báo cáo."""
    s = np.asarray(s, dtype=float)
    u = np.asarray(u_ht, dtype=float)
    taus = np.atleast_1d(np.asarray(taus, dtype=float))
    den = u.sum()
    if den <= 0:
        return np.zeros(taus.shape[0])
    order = np.argsort(s)
    s_sorted, cum = s[order], np.cumsum(u[order])
    k = np.searchsorted(s_sorted, taus, side="right")
    num = np.where(k > 0, cum[np.maximum(k - 1, 0)], 0.0)
    return num / den


def fnr_naive(s: np.ndarray, y: np.ndarray, observed: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """FNR chỉ trên các incident có label, bỏ qua cách chúng được chọn (baseline B1)."""
    s = np.asarray(s, dtype=float)
    pos = np.asarray(observed, dtype=bool) & (np.asarray(y) == 1)
    return fnr_empirical(s[pos], np.ones(int(pos.sum())), taus)


def fnr_empirical(s: np.ndarray, y: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Đường FNR thực nghiệm trên label đầy đủ (đánh giá và oracle)."""
    s = np.asarray(s, dtype=float)
    taus = np.atleast_1d(np.asarray(taus, dtype=float))
    pos = np.sort(s[np.asarray(y) == 1])
    if pos.size == 0:
        return np.zeros(taus.shape[0])
    return np.searchsorted(pos, taus, side="right") / pos.size
