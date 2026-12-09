"""Shared tools for alert-level data (AIT-ADS, the alert sets of CATS, a SOC lab).

Alert files are JSON Lines. Field names differ between tools and datasets, so
every loader takes a mapping ``{column: "dotted.path"}``. The presets below
follow the usual Wazuh and Suricata (EVE) alert formats; check them against
the files you download before trusting the output.

The decision unit is the alert. ``build_alert_table`` turns labeled alerts
into the canonical table used by the scorers and the simulator.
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
    """Value at ``a.b.c`` in nested dicts, or ``None``."""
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
    """Read JSON Lines files and extract ``fields``; ``time`` is parsed as UTC."""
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
        raise ValueError("fields must define a 'time' column")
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
    """1 for alerts that fall inside an attack window ``[start, end]``.

    ``windows`` has columns ``start`` and ``end`` (and ``key`` when windows are
    specific to a scenario or host).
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
    """Phases for a leave-one-tenant-out split (see ``build_alert_table``)."""
    org = org.astype(str).to_numpy()
    held = org == holdout
    if not held.any():
        raise ValueError(f"tenant {holdout!r} not found; available: {sorted(set(org))}")
    if held.all():
        raise ValueError("the held-out tenant is the only tenant: nothing left for history")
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
    """Canonical alert table: time, tenant, phase, label and label-free features.

    Phases follow time order (``fracs``). With ``holdout_tenant`` the split is
    leave-one-tenant-out instead: every other tenant is history (S1), and the
    held-out tenant is split in time into warm-up (the first ``warmup_frac``,
    S2) and evaluation (S3). For AIT-ADS a tenant is an attack scenario.

    Vocabularies are chosen on S1. ``rule_volume_1h`` counts earlier alerts of
    the same rule in the previous hour (no labels involved).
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
