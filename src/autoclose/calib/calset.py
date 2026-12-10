"""Dữ liệu mà calibrator được phép thấy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CalibrationSet:
    """Các incident dùng được cho calibration tại một thời điểm.

    Parameters
    ----------
    s
        Score của các incident (càng cao càng đáng ngờ).
    y
        Label (1 = incident thật). Phải là ``NaN`` với mọi incident chưa quan sát
        được kết quả tại thời điểm calibration: bị đóng và không được audit, hoặc
        chưa matured. Constructor bắt buộc điều này, nên calibrator không thể vô
        tình đọc một label ẩn.
    observed
        ``O_i``: label đã quan sát được và đã matured.
    p
        ``p_i = P(O_i = 1 | X_i, past)``, biết trước theo thiết kế: 1 với incident
        được escalate, xác suất audit với incident bị đóng. Có thể bằng 0 với
        incident bị đóng khi không có kế hoạch audit; khi đó rủi ro của chúng
        không định danh được và các calibrator có chứng nhận từ chối auto-close.
    m
        Xác suất mô hình đã calibrate ``m(X_i)``, cố định trước window.
    group
        Nhóm tenant của từng incident, tùy chọn (cho Mondrian calibration).
    features
        Covariate tùy chọn, dùng để ước lượng density ratio giữa các tenant.
    deployed
        Threshold có hiệu lực khi từng incident được quyết định, tùy chọn (dùng
        cho baseline chỉ dựa trên audit).
    floor
        Cận dưới tùy chọn của ``p_i`` do audit design cố định *trước khi* incident
        đến: audit rate của design đồng đều, ``pi_min`` của design chủ động, 1 khi
        threshold được triển khai không đóng gì. Nó xác định miền giá trị của số
        hạng của mỗi incident trong chứng nhận.
    """

    s: np.ndarray
    y: np.ndarray
    observed: np.ndarray
    p: np.ndarray
    m: np.ndarray | None = None
    group: np.ndarray | None = None
    features: np.ndarray | None = None
    deployed: np.ndarray | None = None
    floor: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.s = np.asarray(self.s, dtype=float)
        n = self.s.shape[0]
        self.y = np.asarray(self.y, dtype=float)
        self.observed = np.asarray(self.observed, dtype=bool)
        self.p = np.asarray(self.p, dtype=float)
        for name in ("y", "observed", "p"):
            if getattr(self, name).shape[0] != n:
                raise ValueError(f"{name} có độ dài {getattr(self, name).shape[0]}, cần {n}")
        if self.m is not None:
            self.m = np.asarray(self.m, dtype=float)
            if self.m.shape[0] != n:
                raise ValueError("m có độ dài sai")
            if np.any((self.m < 0) | (self.m > 1)):
                raise ValueError("m phải nằm trong [0, 1]")
        if self.group is not None:
            self.group = np.asarray(self.group)
            if self.group.shape[0] != n:
                raise ValueError("group có độ dài sai")
        if self.features is not None:
            self.features = np.asarray(self.features, dtype=float)
            if self.features.ndim == 1:
                self.features = self.features[:, None]
            if self.features.shape[0] != n:
                raise ValueError("features có số dòng sai")
        if self.deployed is not None:
            self.deployed = np.asarray(self.deployed, dtype=float)
            if self.deployed.shape[0] != n:
                raise ValueError("deployed có độ dài sai")
        if self.floor is not None:
            self.floor = np.asarray(self.floor, dtype=float)
            if self.floor.shape[0] != n:
                raise ValueError("floor có độ dài sai")
            if np.any((self.floor < 0) | (self.floor > 1)) or np.any(self.p < self.floor - 1e-12):
                raise ValueError("floor phải nằm trong [0, 1] và không lớn hơn propensity nào")
        if np.any(~self.observed & ~np.isnan(self.y)):
            raise ValueError("calibrator nhìn thấy label của một incident chưa được quan sát")
        if np.any(self.observed & np.isnan(self.y)):
            raise ValueError("một incident đã quan sát lại không có label")
        yo = self.y[self.observed]
        if np.any((yo != 0) & (yo != 1)):
            raise ValueError("label phải là 0 hoặc 1")
        if np.any((self.p < 0) | (self.p > 1)):
            raise ValueError("propensities phải nằm trong [0, 1]")
        if np.any(self.observed & (self.p <= 0)):
            raise ValueError("một incident đã quan sát có propensity 0")

    @property
    def n(self) -> int:
        return int(self.s.shape[0])

    def labeled_positives(self) -> int:
        """Số incident thật đã quan sát được."""
        return int(np.sum(self.observed & (self.y == 1)))

    def subset(self, mask: np.ndarray) -> CalibrationSet:
        mask = np.asarray(mask)
        return CalibrationSet(
            s=self.s[mask],
            y=self.y[mask],
            observed=self.observed[mask],
            p=self.p[mask],
            m=None if self.m is None else self.m[mask],
            group=None if self.group is None else self.group[mask],
            features=None if self.features is None else self.features[mask],
            deployed=None if self.deployed is None else self.deployed[mask],
            floor=None if self.floor is None else self.floor[mask],
        )

    def covariates(self) -> np.ndarray:
        """Covariate cho ước lượng density ratio: ``features`` hoặc ``[s, m]``."""
        if self.features is not None:
            return self.features
        cols = [self.s]
        if self.m is not None:
            cols.append(self.m)
        return np.column_stack(cols)
