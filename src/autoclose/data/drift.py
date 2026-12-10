"""Drift có kiểm soát trên một bảng đã chấm điểm (thực nghiệm E4 trên dữ liệu thật).

* ``prevalence``: sau điểm thay đổi, các mẫu âm được lấy bớt để tỷ lệ incident
  thật tăng gấp đôi (tối đa 0.95);
* ``scorer``: sau điểm thay đổi, một tỷ lệ ``q`` đơn vị nhận đầu ra của mô hình
  đã đóng băng khi các feature quan trọng nhất bị làm hỏng (``s_degraded``,
  ``m_degraded``, do ``autoclose.scorers.train`` ghi); bảng không có các cột này
  thì thay score bằng nhiễu đều trong khi ``m`` giữ nguyên như khi fit;
* kịch bản "detector mới" cần chuẩn bị lại GUIDE với ``--holdout-detector-frac``
  để scorer không bao giờ thấy các detector đó.

Điểm thay đổi là một phân vị của khoảng thời gian S3.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def change_time(df: pd.DataFrame, at: float) -> float:
    t3 = df.loc[df["phase"] == "S3", "t"]
    return float(t3.min() + at * (t3.max() - t3.min()))


def prevalence_shift(df: pd.DataFrame, at: float, factor: float, rng: np.random.Generator) -> pd.DataFrame:
    t0 = change_time(df, at)
    after = df["t"] >= t0
    p = float(df.loc[after, "y"].mean())
    target = min(factor * p, 0.95)
    if p <= 0 or p >= target:
        return df
    keep_neg = p * (1 - target) / (target * (1 - p))
    drop = after & (df["y"] == 0) & (rng.random(len(df)) > keep_neg)
    return df[~drop].reset_index(drop=True)


def score_noise(df: pd.DataFrame, at: float, q: float, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()
    after = (out["t"] >= change_time(out, at)).to_numpy()
    noisy = after & (rng.random(len(out)) < q)
    if {"s_degraded", "m_degraded"} <= set(out.columns):
        out.loc[noisy, "s"] = out.loc[noisy, "s_degraded"]
        out.loc[noisy, "m"] = out.loc[noisy, "m_degraded"]
    else:
        out.loc[noisy, "s"] = rng.random(int(noisy.sum()))
    return out


def apply_drift(df: pd.DataFrame, spec: dict | None, rng: np.random.Generator) -> pd.DataFrame:
    """Áp dụng ``{"type": "prevalence"|"scorer", "at": 0.3, "factor": 2.0, "q": 1.0}``."""
    if not spec or not spec.get("type"):
        return df
    kind = spec["type"]
    at = float(spec.get("at", 0.3))
    if kind == "prevalence":
        return prevalence_shift(df, at, float(spec.get("factor", 2.0)), rng)
    if kind == "scorer":
        return score_noise(df, at, float(spec.get("q", 1.0)), rng)
    raise ValueError(f"loại drift không hợp lệ cho dữ liệu dạng bảng: {kind!r}")
