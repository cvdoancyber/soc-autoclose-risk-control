"""Aggregate per-window simulation records into one row per configuration and method."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .stats import binom_test_greater, clopper_pearson, cluster_bootstrap_ci, one_window_per_stream


def summarize(runs: pd.DataFrame, by: list[str], delta: float, seed: int = 0, n_boot: int = 1000) -> pd.DataFrame:
    """Summary metrics per group.

    Columns
    -------
    viol_in_rate, viol_in_lo, viol_in_hi
        Frequency of in-window violations over all (stream, window) pairs with a
        cluster-bootstrap interval over streams.
    viol_in_k, viol_in_n, viol_in_cp_hi, viol_in_p
        The same event on one window per stream: count, number of streams,
        upper 95% Clopper-Pearson bound and the binomial p-value of
        "frequency <= delta".
    viol_dep_rate
        Frequency of violations on the deployment window (effect of drift).
    rel_automation_mean, rel_automation_median
        Auto-closed share relative to the oracle.
    audit_rate_mean
        Audits per auto-closed incident, pooled over all windows.
    """
    rows = []
    for key, part in runs.groupby(by, dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        rec = dict(zip(by, key))
        rec["n_streams"] = int(part["stream"].nunique())
        rec["n_windows"] = int(len(part))
        est, lo, hi = cluster_bootstrap_ci(part["viol_in"].astype(float), part["stream"], n_boot=n_boot, seed=seed)
        rec.update(viol_in_rate=est, viol_in_lo=lo, viol_in_hi=hi)
        one = one_window_per_stream(part, seed=seed)
        k, n = int(one["viol_in"].sum()), int(len(one))
        rec.update(
            viol_in_k=k,
            viol_in_n=n,
            viol_in_cp_hi=clopper_pearson(k, n, 0.95, side="upper")[1],
            viol_in_p=binom_test_greater(k, n, delta),
        )
        est, lo, hi = cluster_bootstrap_ci(part["viol_dep"].astype(float), part["stream"], n_boot=n_boot, seed=seed)
        rec.update(viol_dep_rate=est, viol_dep_lo=lo, viol_dep_hi=hi)
        rel = part["rel_automation"].astype(float)
        rec.update(
            automation_mean=float(part["automation"].mean()),
            rel_automation_mean=float(rel.mean()),
            rel_automation_median=float(rel.median()),
            # audits per auto-closed incident, pooled over windows (windows that close nothing do not count)
            audit_rate_mean=float(part["n_audited"].sum() / part["n_closed"].sum()) if part["n_closed"].sum() else 0.0,
            missed_per_1000_mean=float(part["missed_per_1000"].mean()),
            load_per_day_mean=float(part["load_per_day"].mean()),
            risk_dep_mean=float(part["risk_dep"].mean()),
        )
        if "worst_group_viol_in" in part.columns:
            rec["worst_group_viol_in_rate"] = float(part["worst_group_viol_in"].astype(float).mean())
        if "viol_for_in" in part.columns and part["viol_for_in"].notna().any():
            vf = one["viol_for_in"].dropna().astype(bool)
            rec.update(
                viol_for_in_rate=float(part["viol_for_in"].dropna().astype(float).mean()),
                viol_for_in_k=int(vf.sum()),
                viol_for_in_n=int(vf.size),
                viol_for_in_p=binom_test_greater(int(vf.sum()), int(vf.size), delta) if vf.size else np.nan,
            )
        rows.append(rec)
    return pd.DataFrame(rows)


def recovery_windows(runs: pd.DataFrame, change_window: int, by: list[str], level: float) -> pd.DataFrame:
    """Windows from the change point until the deployment violation rate is back at most ``level``.

    The curve is the violation frequency across streams per window. A
    configuration that never exceeds ``level`` after the change recovers in 0
    windows; one that exceeds it and never comes back is censored (NaN).
    ``windows_above`` counts the windows after the change above ``level``.
    """
    out = []
    for key, part in runs.groupby(by, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        curve = part.groupby("window")["viol_dep"].mean()
        after = curve[curve.index >= change_window]
        above = after[after > level]
        if above.empty:
            rec = 0
        else:
            back = after[(after.index > above.index.min()) & (after <= level)]
            rec = int(back.index.min() - change_window) if len(back) else np.nan
        out.append({**dict(zip(by, key)), "recovery_windows": rec, "windows_above": int(above.size)})
    return pd.DataFrame(out)
