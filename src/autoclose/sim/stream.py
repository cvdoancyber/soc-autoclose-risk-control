"""Incident stream: kiểm tra, nhân bản và nhóm tenant."""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("t", "org", "phase", "s", "m", "y")
PHASES = ("S1", "S2", "S3")


def validate_stream(df: pd.DataFrame) -> None:
    """Kiểm tra các cột chuẩn của một incident stream.

    ``t`` số giờ từ lúc bắt đầu, ``org`` tenant, ``phase`` thuộc S1/S2/S3,
    ``s`` score, ``m`` xác suất đã calibrate, ``y`` label ẩn (0/1).
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"stream thiếu các cột {missing}")
    if not set(pd.unique(df["phase"])) <= set(PHASES):
        raise ValueError("phase phải là một trong S1, S2, S3")
    if df[["s", "m"]].isna().any().any():
        raise ValueError("score và xác suất không được thiếu")
    if not df["y"].isin([0, 1]).all():
        raise ValueError("label phải là 0 hoặc 1")


def add_common_random_numbers(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Gắn các lần rút ngẫu nhiên theo từng incident, dùng chung cho mọi phương pháp trên cùng stream.

    ``u_audit`` quyết định audit (được audit nếu ``u_audit < pi``) và ``z_delay``
    điều khiển label delay. Dùng chung chúng làm cho so sánh giữa các phương pháp
    là theo cặp.
    """
    out = df.copy()
    out["u_audit"] = rng.random(len(out))
    out["z_delay"] = rng.standard_normal(len(out))
    return out


def org_bootstrap(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Lấy mẫu lại tenant có hoàn lại, giữ nguyên dòng thời gian của từng tenant.

    Dùng để tạo replicate stream từ một bộ dữ liệu thật duy nhất. Các bản sao của
    cùng một tenant nhận mã định danh khác nhau.
    """
    orgs = pd.unique(df["org"])
    picks = rng.choice(len(orgs), size=len(orgs), replace=True)
    by_org = {o: g for o, g in df.groupby("org", sort=False)}
    parts = []
    for k, idx in enumerate(picks):
        part = by_org[orgs[idx]].copy()
        part["org"] = f"{orgs[idx]}#{k}"
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values("t", kind="mergesort").reset_index(drop=True)


def volume_groups(history: pd.DataFrame, orgs: pd.Series, n_groups: int) -> np.ndarray:
    """Xếp tenant vào ``n_groups`` nhóm theo khối lượng incident trong S1.

    Tenant chưa từng thấy trong S1 (tenant mới) có nhóm riêng ``n_groups``.
    """
    counts = history.loc[history["phase"] == "S1", "org"].value_counts()
    if counts.empty:
        return np.full(len(orgs), n_groups, dtype=int)
    k = int(min(n_groups, len(counts)))
    bins = pd.qcut(counts.rank(method="first"), k, labels=False)
    mapping = dict(zip(counts.index, bins.astype(int)))
    return orgs.map(mapping).fillna(n_groups).astype(int).to_numpy()
