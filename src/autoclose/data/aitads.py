"""AIT Alert Data Set (AIT-ADS): Wazuh and Suricata alerts from eight attack scenarios.

The data set (Zenodo record 8263181) provides alerts per scenario and tool.
Labels are derived from attack time windows: prepare a CSV with columns
``scenario,start,end`` (one row per attack step) from the data set's
documentation and pass it as ``windows``. Each scenario is treated as a
tenant, which allows leave-one-scenario-out evaluation.

Expected layout (adapt ``pattern`` if the archive differs)::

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
    """Load every scenario under ``root`` and label alerts by attack windows.

    With ``holdout_scenario`` the table is split leave-one-scenario-out: the
    other scenarios train the scorer, the held-out one is replayed.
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
        raise FileNotFoundError(f"no alert files found under {root}")
    alerts = pd.concat(frames, ignore_index=True).sort_values("time", kind="mergesort")
    win = windows if isinstance(windows, pd.DataFrame) else pd.read_csv(windows)
    y = label_by_windows(alerts, win, key="scenario")
    return build_alert_table(alerts, y, org_col="scenario", holdout_tenant=holdout_scenario)
