"""Kiểm định một phía cho trung bình của một biến trong [0, 1].

Mọi kiểm định trả lời cùng một câu hỏi: với các quan sát ``w`` trong [0, 1]
(theo thứ tự đến) và ngưỡng ``c``, có bác bỏ được ``H0: E[w] >= c`` ở mức
``delta`` không? Bác bỏ nghĩa là threshold đang xét được kết luận *an toàn*.

``c`` cũng có thể là một giá trị cho mỗi quan sát (miền giá trị theo từng đơn
vị, khi audit design thay đổi giữa các window); khi đó giả thuyết null là
``E[w_i | past] >= c_i`` với mọi ``i``. Kiểm định Hoeffding hợp lệ với các quan
sát độc lập; kiểm định betting hợp lệ với các quan sát đến tuần tự dưới design
predictable (bất đẳng thức Ville). Bound empirical Bernstein của Maurer và
Pontil giả định các quan sát cùng phân phối; trong closed loop design thay đổi
giữa các window, nên nó chỉ được báo cáo như một ablation.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def hoeffding_test(w: np.ndarray, c, delta: float) -> bool:
    """Bác bỏ nếu ``mean(w) + sqrt(log(1/delta) / (2n)) < mean(c)`` (Hoeffding, 1963)."""
    w = np.asarray(w, dtype=float)
    n = w.size
    if n == 0:
        return False
    return bool(w.mean() + np.sqrt(np.log(1.0 / delta) / (2.0 * n)) < float(np.mean(c)))


def bernstein_test(w: np.ndarray, c: float, delta: float) -> bool:
    """Bound empirical Bernstein của Maurer và Pontil (2009, Định lý 4).

    Với xác suất ít nhất ``1 - delta``,
    ``E[w] <= mean(w) + sqrt(2 V log(2/delta) / n) + 7 log(2/delta) / (3 (n - 1))``,
    trong đó ``V`` là phương sai mẫu không chệch.
    """
    w = np.asarray(w, dtype=float)
    n = w.size
    if n < 2:
        return False
    log_term = np.log(2.0 / delta)
    var = w.var(ddof=1)
    ucb = w.mean() + np.sqrt(2.0 * var * log_term / n) + 7.0 * log_term / (3.0 * (n - 1))
    return bool(ucb < float(np.mean(c)))


def betting_test(
    w: np.ndarray,
    c,
    delta: float,
    truncation: float = 0.75,
    known_n: bool = True,
) -> bool:
    """Testing by betting (Waudby-Smith và Ramdas, 2024).

    Vốn ``K_t = prod_{i<=t} (1 + lambda_i (c - w_i))`` với ``lambda_i`` predictable
    trong ``[0, truncation / (1 - c)]`` là một supermartingale không âm dưới
    ``H0: E[w_i | past] >= c``. Theo bất đẳng thức Ville,
    ``P(sup_t K_t >= 1/delta) <= delta``, nên ``H0`` bị bác bỏ ngay khi vốn chạm
    ``1/delta``.

    ``lambda_i`` là predictable plug-in của bài báo: nó dùng ước lượng chạy của
    trung bình và phương sai tính chỉ từ ``w_1 .. w_{i-1}``. Với ``known_n``, dùng
    dạng cho cỡ mẫu cố định; nếu không, dùng dạng anytime với ``t log(1 + t)``.
    """
    w = np.asarray(w, dtype=float)
    n = w.size
    if n == 0:
        return False
    c_arr = np.broadcast_to(np.asarray(c, dtype=float), w.shape)
    if np.all(c_arr >= 1.0):
        return True  # mọi số hạng <= 0: ràng buộc đúng một cách tất định
    if np.all(c_arr <= 0.0):
        return False  # mọi số hạng >= 0: không thể chứng nhận ràng buộc
    d = w - c_arr  # E[d_i | past] >= 0 dưới H0
    t = np.arange(1, n + 1, dtype=float)
    mu_hat = (0.5 - float(c_arr.mean()) + np.cumsum(d)) / (t + 1.0)  # prior: w = 1/2
    sig2 = (0.25 + np.cumsum((d - mu_hat) ** 2)) / (t + 1.0)
    sig2_prev = np.empty(n)
    sig2_prev[0] = 0.25
    sig2_prev[1:] = sig2[:-1]
    log_inv = np.log(1.0 / delta)
    if known_n:
        lam = np.sqrt(2.0 * log_inv / (n * sig2_prev))
    else:
        lam = np.sqrt(2.0 * log_inv / (sig2_prev * t * np.log1p(t)))
    cap = truncation / np.maximum(1.0 - c_arr, 1e-12)
    np.minimum(lam, cap, out=lam)
    lam[c_arr <= 0.0] = 0.0  # số hạng chỉ có thể >= c thì không mang bằng chứng
    log_capital = np.cumsum(np.log1p(-lam * d))
    return bool(log_capital.max() >= log_inv)


BOUND_TESTS: dict[str, Callable[[np.ndarray, float, float], bool]] = {
    "hoeffding": hoeffding_test,
    "eb": bernstein_test,
    "bernstein": bernstein_test,
    "betting": betting_test,
}
