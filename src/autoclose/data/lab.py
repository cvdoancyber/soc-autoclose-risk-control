"""SOC lab: gán label cho alert từ nhật ký thực thi tấn công.

Lab (Wazuh hoặc Security Onion với Sysmon, Zeek và Suricata; hoạt động lành
tính từ SOCBED; tấn công theo lịch với Caldera hoặc Atomic Red Team) tạo ra hai
file:

* alert dạng JSON Lines (mặc định theo preset Wazuh);
* nhật ký tấn công dạng CSV với các cột ``time,host,technique`` do bộ lập lịch
  tấn công ghi.

Một alert được gán label thật khi nó xuất hiện trên máy bị tấn công trong
khoảng ``[time - before, time + after]`` quanh một kỹ thuật đã thực thi.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .alerts import WAZUH_FIELDS, build_alert_table, load_jsonl

BEFORE = pd.Timedelta(minutes=1)
AFTER = pd.Timedelta(minutes=30)


def label_from_attack_log(
    alerts: pd.DataFrame,
    attack_log: pd.DataFrame,
    before: pd.Timedelta = BEFORE,
    after: pd.Timedelta = AFTER,
) -> np.ndarray:
    """1 với alert trên máy bị tấn công và gần về thời gian với một kỹ thuật đã thực thi."""
    t = pd.to_datetime(alerts["time"], utc=True)
    host = alerts["host"].astype(str).to_numpy()
    log_t = pd.to_datetime(attack_log["time"], utc=True)
    y = np.zeros(len(alerts), dtype=int)
    for when, target in zip(log_t, attack_log["host"].astype(str)):
        inside = (t >= when - before) & (t <= when + after)
        y |= (inside.to_numpy() & (host == target)).astype(int)
    return y


def load_lab(
    alert_files: list[str | Path],
    attack_log: str | Path | pd.DataFrame,
    fields: dict[str, str] | None = None,
    before_minutes: float = 1.0,
    after_minutes: float = 30.0,
) -> pd.DataFrame:
    """Bảng alert chuẩn cho lab; mỗi máy là một tenant."""
    alerts = load_jsonl(alert_files, fields or WAZUH_FIELDS, source="lab")
    log = attack_log if isinstance(attack_log, pd.DataFrame) else pd.read_csv(attack_log)
    y = label_from_attack_log(alerts, log, pd.Timedelta(minutes=before_minutes), pd.Timedelta(minutes=after_minutes))
    return build_alert_table(alerts, y, org_col="host")
