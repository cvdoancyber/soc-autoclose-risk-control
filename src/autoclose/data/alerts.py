"""Công cụ dùng chung cho dữ liệu cấp alert (AIT-ADS, các bộ alert của CATS, SOC lab).

File alert ở dạng JSON Lines. Tên trường khác nhau giữa các công cụ và bộ dữ
liệu, nên mọi loader nhận một ánh xạ ``{column: "dotted.path"}``. Các preset
dưới đây theo định dạng alert thông dụng của Wazuh và Suricata (EVE); hãy đối
chiếu với các file bạn tải về trước khi tin kết quả.

Đơn vị quyết định là alert. ``build_alert_table`` biến các alert đã có label
thành bảng chuẩn dùng cho scorer và bộ mô phỏng.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from ..features.temporal import as_seconds, assign_phases, top_counts, trailing_count

WAZUH_FIELDS = {
    "time": "timestamp",
    "rule_id": "rule.id",
    "rule_level": "rule.level",
    "rule_groups": "rule.groups",
    "host": "agent.name",
}
SURICATA_FIELDS = {
    "time": "timestamp",
    "rule_id": "alert.signature_id",
    "rule_level": "alert.severity",
    "rule_groups": "alert.category",
    "host": "dest_ip",
}
PRESETS = {"wazuh": WAZUH_FIELDS, "suricata": SURICATA_FIELDS}


def get_path(record: dict, dotted: str):
    """Giá trị tại ``a.b.c`` trong dict lồng nhau, hoặc ``None``."""
    cur = record
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    if isinstance(cur, list):
        return ";".join(map(str, cur))
    return cur


def _open(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else open(path, encoding="utf-8")


def load_jsonl(paths: Iterable[str | Path], fields: dict[str, str], source: str | None = None) -> pd.DataFrame:
    """Đọc các file JSON Lines và trích ``fields``; ``time`` được parse theo UTC."""
    rows = []
    for path in paths:
        with _open(Path(path)) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rows.append({col: get_path(rec, dotted) for col, dotted in fields.items()})
    df = pd.DataFrame(rows, columns=list(fields))
    if "time" not in df.columns:
        raise ValueError("fields phải định nghĩa cột 'time'")
    df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601")
    if source is not None:
        df["source"] = source
    return df.sort_values("time", kind="mergesort").reset_index(drop=True)


def label_by_windows(
    alerts: pd.DataFrame,
    windows: pd.DataFrame,
    key: str | None = None,
    time_col: str = "time",
) -> np.ndarray:
    """1 với alert rơi vào một khoảng thời gian tấn công ``[start, end]``.

    ``windows`` có các cột ``start`` và ``end`` (và ``key`` khi khoảng thời gian
    gắn với một kịch bản hoặc một máy cụ thể).
    """
    t = pd.to_datetime(alerts[time_col], utc=True)
    start = pd.to_datetime(windows["start"], utc=True)
    end = pd.to_datetime(windows["end"], utc=True)
    y = np.zeros(len(alerts), dtype=int)
    for i in range(len(windows)):
        inside = (t >= start.iloc[i]) & (t <= end.iloc[i])
        if key is not None:
            inside &= alerts[key].astype(str) == str(windows[key].iloc[i])
        y |= inside.to_numpy().astype(int)
    return y


def leave_one_tenant_out(t: pd.Series, org: pd.Series, holdout: str, warmup_frac: float = 0.2) -> np.ndarray:
    """Phase cho cách chia leave-one-tenant-out (xem ``build_alert_table``)."""
    org = org.astype(str).to_numpy()
    held = org == holdout
    if not held.any():
        raise ValueError(f"không tìm thấy tenant {holdout!r}; các tenant có: {sorted(set(org))}")
    if held.all():
        raise ValueError("tenant giữ lại là tenant duy nhất: không còn gì làm lịch sử")
    phase = np.full(org.shape[0], "S1", dtype=object)
    tt = as_seconds(t)[held]
    cut = np.quantile(tt, warmup_frac)
    phase[np.flatnonzero(held)] = np.where(tt < cut, "S2", "S3")
    return phase


def build_alert_table(
    alerts: pd.DataFrame,
    label: np.ndarray,
    org_col: str,
    categorical: tuple[str, ...] = ("rule_id", "rule_groups", "source"),
    numeric: tuple[str, ...] = ("rule_level",),
    top_k: int = 30,
    fracs: tuple[float, float, float] = (0.4, 0.1, 0.5),
    holdout_tenant: str | None = None,
    warmup_frac: float = 0.2,
) -> pd.DataFrame:
    """Bảng alert chuẩn: thời gian, tenant, phase, label và các feature không chứa label.

    Phase theo thứ tự thời gian (``fracs``). Với ``holdout_tenant``, cách chia thay
    bằng leave-one-tenant-out: mọi tenant khác là lịch sử (S1), còn tenant giữ lại
    được chia theo thời gian thành warm-up (phần ``warmup_frac`` đầu, S2) và đánh
    giá (S3). Với AIT-ADS, một tenant là một kịch bản tấn công.

    Bộ từ vựng được chọn trên S1. ``rule_volume_1h`` đếm các alert trước đó của
    cùng rule trong một giờ trước (không dùng label).
    """
    df = alerts.reset_index(drop=True).copy()
    out = pd.DataFrame(
        {
            "t": as_seconds(df["time"]) / 3600.0,
            "org": df[org_col].astype(str),
            "y": np.asarray(label, dtype=int),
        }
    )
    if holdout_tenant is None:
        out["phase"] = assign_phases(out["t"], fracs)
    else:
        out["phase"] = leave_one_tenant_out(out["t"], out["org"], str(holdout_tenant), warmup_frac)
    s1 = (out["phase"] == "S1").to_numpy()
    unit = pd.Series(np.arange(len(df)))
    blocks = [out]
    for col in categorical:
        if col in df.columns:
            blocks.append(top_counts(unit, df[col].astype(str), s1, top_k, col).reindex(unit.index, fill_value=0))
    for col in numeric:
        if col in df.columns:
            blocks.append(pd.to_numeric(df[col], errors="coerce").fillna(-1).rename(col).to_frame())
    table = pd.concat(blocks, axis=1)
    if "rule_id" in df.columns:
        table["rule_volume_1h"] = trailing_count(out["t"], df["rule_id"].astype(str), 1.0)
    table["hour"] = pd.to_datetime(df["time"], utc=True).dt.hour.to_numpy()
    table["heldout"] = False
    return table.sort_values("t", kind="mergesort").reset_index(drop=True)
