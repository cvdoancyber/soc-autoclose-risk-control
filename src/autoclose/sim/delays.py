"""Label delay và label maturity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class DelayModel:
    """Thời gian (giờ, phân phối lognormal) đến khi verdict của analyst được ghi nhận.

    Incident được escalate và incident được audit có trung vị riêng. Delay bị cắt
    tại ``L_max``, phân vị ``maturity_quantile`` của phân phối chậm hơn trong hai
    phân phối; điều này mô hình hóa một hạn chót xử lý và bảo đảm rằng "đã quyết
    định cách đây ít nhất ``L_max``" kéo theo "label đã có nếu quan sát được" (giả
    định A4). Chỉ incident đã matured mới vào calibration, nên delay phụ thuộc
    label không thể làm chệch các ước lượng.
    """

    escalated_median_h: float = 2.0
    escalated_sigma: float = 0.5
    audited_median_h: float = 8.0
    audited_sigma: float = 0.5
    maturity_quantile: float = 0.99

    def l_max(self) -> float:
        z = float(stats.norm.ppf(self.maturity_quantile))
        return float(
            max(
                self.escalated_median_h * np.exp(self.escalated_sigma * z),
                self.audited_median_h * np.exp(self.audited_sigma * z),
            )
        )

    def sample(self, normals: np.ndarray, audited: np.ndarray) -> np.ndarray:
        """Delay từ các biến chuẩn rút sẵn (common random numbers dùng chung giữa các phương pháp)."""
        normals = np.asarray(normals, dtype=float)
        audited = np.asarray(audited, dtype=bool)
        med = np.where(audited, self.audited_median_h, self.escalated_median_h)
        sig = np.where(audited, self.audited_sigma, self.escalated_sigma)
        return np.minimum(med * np.exp(sig * normals), self.l_max())

    @classmethod
    def from_dict(cls, d: dict | None) -> DelayModel:
        return cls(**(d or {}))
