"""AIT Alert Data Set (AIT-ADS): alert Wazuh và Suricata từ tám kịch bản tấn công.

Bộ dữ liệu (Zenodo record 8263181) cung cấp alert theo từng kịch bản và công cụ.
Label suy ra từ các khoảng thời gian tấn công: chuẩn bị một file CSV có các cột
``scenario,start,end`` (mỗi dòng một bước tấn công) theo tài liệu của bộ dữ
liệu và truyền vào ``windows``. Mỗi kịch bản được coi là một tenant, cho phép
đánh giá leave-one-scenario-out.

Cấu trúc thư mục cần có (sửa ``pattern`` nếu bản lưu trữ khác)::

    <root>/<scenario>/wazuh*.json[.gz]
    <root>/<scenario>/suricata*.json[.gz]
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .alerts import PRESETS, build_alert_table, label_by_windows, load_jsonl


def load_aitads(
    root: str | Path,
    windows: str | Path | pd.DataFrame,
    tools: tuple[str, ...] = ("wazuh", "suricata"),
    pattern: str = "{tool}*.json*",
    holdout_scenario: str | None = None,
) -> pd.DataFrame:
    """Nạp mọi kịch bản dưới ``root`` và gán label cho alert theo khoảng thời gian tấn công.

    Với ``holdout_scenario``, bảng được chia leave-one-scenario-out: các kịch bản
    khác dùng để huấn luyện scorer, kịch bản được giữ lại được phát lại.
    """
    root = Path(root)
    frames = []
    for scenario_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for tool in tools:
            files = sorted(scenario_dir.glob(pattern.format(tool=tool)))
            if not files:
                continue
            df = load_jsonl(files, PRESETS[tool], source=tool)
            df["scenario"] = scenario_dir.name
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"không tìm thấy file alert nào trong {root}")
    alerts = pd.concat(frames, ignore_index=True).sort_values("time", kind="mergesort")
    win = windows if isinstance(windows, pd.DataFrame) else pd.read_csv(windows)
    y = label_by_windows(alerts, win, key="scenario")
    return build_alert_table(alerts, y, org_col="scenario", holdout_tenant=holdout_scenario)
