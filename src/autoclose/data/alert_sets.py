"""Các bộ alert đi kèm công cụ đánh giá triage CATS.

CATS là một công cụ, không phải bộ dữ liệu; nó được đánh giá trên tám bộ alert
từ năm nguồn (DEDALE, ERPCorp, AIT-ADS, SOCBED, một bản mô phỏng APT29), bảy bộ
trong số đó công khai, có label đúng/sai cho từng alert. Các bộ này ở dạng JSON
Lines; khi nạp cần chỉ ra trường label và đường dẫn của các trường khác. Hãy đối
chiếu tên trường với các file bạn có.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .alerts import build_alert_table, load_jsonl


def load_alert_set(
    paths: list[str | Path],
    fields: dict[str, str],
    label_field: str = "label",
    true_values: tuple = (True, 1, "true", "True", "TP", "malicious"),
    org_col: str | None = None,
) -> pd.DataFrame:
    """Nạp một bộ alert; ``fields`` phải gồm ``time`` và ``label_field``."""
    if label_field not in fields:
        raise ValueError(f"fields phải ánh xạ cột label {label_field!r}")
    alerts = load_jsonl(paths, fields)
    y = alerts[label_field].isin(true_values).to_numpy().astype(int)
    if org_col is None:
        alerts["tenant"] = Path(paths[0]).stem
        org_col = "tenant"
    return build_alert_table(alerts.drop(columns=[label_field]), np.asarray(y), org_col=org_col)
