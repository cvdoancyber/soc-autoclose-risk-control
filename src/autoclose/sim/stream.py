"""Incident streams: validation, replication and tenant groups."""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("t", "org", "phase", "s", "m", "y")
PHASES = ("S1", "S2", "S3")


def validate_stream(df: pd.DataFrame) -> None:
    """Check the canonical columns of an incident stream.

    ``t`` hours since the start, ``org`` tenant, ``phase`` in S1/S2/S3,
    ``s`` score, ``m`` calibrated probability, ``y`` hidden label (0/1).
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"stream is missing columns {missing}")
    if not set(pd.unique(df["phase"])) <= set(PHASES):
        raise ValueError("phase must be one of S1, S2, S3")
    if df[["s", "m"]].isna().any().any():
        raise ValueError("scores and probabilities must not be missing")
    if not df["y"].isin([0, 1]).all():
        raise ValueError("labels must be 0 or 1")


def add_common_random_numbers(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Attach per-incident random draws shared by every method on the same stream.

    ``u_audit`` decides audits (audited if ``u_audit < pi``) and ``z_delay``
    drives the label delay. Sharing them makes comparisons between methods
    paired.
    """
    out = df.copy()
    out["u_audit"] = rng.random(len(out))
    out["z_delay"] = rng.standard_normal(len(out))
    return out


def org_bootstrap(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Resample tenants with replacement, keeping each tenant's own timeline.

    Used to create replicate streams from a single real dataset. Copies of
    the same tenant get distinct identifiers.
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
    """Assign tenants to ``n_groups`` groups by their incident volume in S1.

    Tenants never seen in S1 (new tenants) get their own group ``n_groups``.
    """
    counts = history.loc[history["phase"] == "S1", "org"].value_counts()
    if counts.empty:
        return np.full(len(orgs), n_groups, dtype=int)
    k = int(min(n_groups, len(counts)))
    bins = pd.qcut(counts.rank(method="first"), k, labels=False)
    mapping = dict(zip(counts.index, bins.astype(int)))
    return orgs.map(mapping).fillna(n_groups).astype(int).to_numpy()
