"""Alert sets distributed with the CATS triage evaluation tool (Fraunhofer FKIE).

CATS is a tool, not a data set; it was evaluated on eight alert sets from
five sources (DEDALE, ERPCorp, AIT-ADS, SOCBED, an APT29 emulation), seven of
them public, with true/false labels per alert. The sets are JSON Lines; give
the label field and the other field paths when loading. Check the field
names against the files you obtain.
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
    """Load one alert set; ``fields`` must include ``time`` and ``label_field``."""
    if label_field not in fields:
        raise ValueError(f"fields must map the label column {label_field!r}")
    alerts = load_jsonl(paths, fields)
    y = alerts[label_field].isin(true_values).to_numpy().astype(int)
    if org_col is None:
        alerts["tenant"] = Path(paths[0]).stem
        org_col = "tenant"
    return build_alert_table(alerts.drop(columns=[label_field]), np.asarray(y), org_col=org_col)
