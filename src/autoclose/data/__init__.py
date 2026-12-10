"""Nguồn dữ liệu: GUIDE, các bộ dữ liệu cấp alert, SOC lab và bộ sinh dữ liệu tổng hợp.

Mọi nguồn được đưa về cùng một bảng chuẩn: mỗi dòng là một đơn vị quyết định
(một incident với GUIDE, một alert với dữ liệu cấp alert) gồm

``t``      thời điểm quyết định, tính bằng giờ từ đầu dữ liệu,
``org``    mã tenant,
``phase``  S1 (huấn luyện scorer), S2 (warm-up), S3 (đánh giá closed loop),
``y``      label dùng làm ground truth (1 = incident thật),
các cột feature, và sau khi chấm điểm là ``s`` (score) và ``m`` (xác suất đã
calibrate).
"""

from .synthetic import QUALITY_PRESETS, SyntheticConfig, SyntheticRiskModel, generate_synthetic

__all__ = ["QUALITY_PRESETS", "SyntheticConfig", "SyntheticRiskModel", "generate_synthetic"]
