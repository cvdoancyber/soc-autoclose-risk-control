"""SOC lab: label alerts from an attack execution log.

The lab (Wazuh or Security Onion with Sysmon, Zeek and Suricata; benign
activity from SOCBED; scheduled attacks with Caldera or Atomic Red Team)
produces two files:

* alerts as JSON Lines (Wazuh preset by default);
* an attack log CSV with columns ``time,host,technique`` written by the
  attack scheduler.

An alert is labeled true when it fires on the attacked host within
``[time - before, time + after]`` of an executed technique.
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
    """1 for alerts on an attacked host close in time to an executed technique."""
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
    """Canonical alert table for the lab; each host is a tenant."""
    alerts = load_jsonl(alert_files, fields or WAZUH_FIELDS, source="lab")
    log = attack_log if isinstance(attack_log, pd.DataFrame) else pd.read_csv(attack_log)
    y = label_from_attack_log(alerts, log, pd.Timedelta(minutes=before_minutes), pd.Timedelta(minutes=after_minutes))
    return build_alert_table(alerts, y, org_col="host")
