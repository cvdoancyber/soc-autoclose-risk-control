"""Run an experiment: expand its grid, simulate every stream, save runs, summary and figures.

Examples::

    python -m autoclose.experiments.run --exp e1 --profile quick
    python -m autoclose.experiments.run --exp e2 --profile full --jobs 8
    python -m autoclose.experiments.run --exp e1 --table data/processed/guide_scored_gbm.parquet
    python -m autoclose.experiments.run --exp e4 --set settings.beta=0.02 --streams 50

Profiles: ``quick`` (small streams, few replicates: smoke tests), ``full``
(the full factor grid, 200 streams) and ``main`` (the main configuration
only, 500 streams).

Outputs go to ``<out>/<exp>/<profile>[-<table name>]/``:
``runs.parquet`` (``runs.csv.gz`` without pyarrow; one row per stream,
configuration, method and window), ``summary.csv``, ``config.json``
(everything needed to rerun) and ``figures/``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ..calib import fixed_threshold_from_labels
from ..config import deep_merge, load_yaml, parse_overrides
from ..data.drift import apply_drift, change_time
from ..data.io import load_table, save_table
from ..data.synthetic import SyntheticConfig, generate_synthetic
from ..eval.metrics import summarize
from ..eval.plots import plot_frontier, plot_validity_automation, plot_windows
from ..sim import SimSettings, add_common_random_numbers, get_method, org_bootstrap, simulate
from .grid import RunConfig, expand

_TABLES: dict[str, pd.DataFrame] = {}

RECORDED_SETTINGS = ("beta", "delta", "budget", "pi_min", "pi_min_ratio", "window_hours", "k_windows")
"""Resolved settings stored with every run, whether or not they are grid factors."""


def _table(path: str) -> pd.DataFrame:
    if path not in _TABLES:
        df = load_table(path)
        for col in ("s", "m", "y", "t", "org", "phase"):
            if col not in df.columns:
                raise ValueError(f"{path} lacks column {col!r}; score it with autoclose.scorers.train first")
        _TABLES[path] = df
    return _TABLES[path]


def build_stream(data: dict, stream: int, seed: int):
    """One replicate stream and its exact risk model (synthetic) or ``None`` (real data)."""
    if data.get("source", "synthetic") == "synthetic":
        return generate_synthetic(SyntheticConfig.from_dict(data.get("synthetic")), seed + stream)
    rng = np.random.default_rng([seed, stream])
    df = _table(data["path"])
    if "heldout" in df.columns:
        held = df["heldout"].astype(bool)
        if data.get("heldout", "exclude") == "exclude":
            df = df[~held]
        else:  # held-out tenants join as new tenants at the start of S3
            df = df[~held | (df["phase"] == "S3")]
    s3_source = df[df["phase"] == "S3"]
    if data.get("bootstrap", True):
        df = org_bootstrap(df, rng)
    df = extend_stream(df, s3_source, int(data.get("extend", 1)), rng)
    df = apply_drift(df, data.get("drift"), rng)
    return add_common_random_numbers(df.reset_index(drop=True), rng), None


def extend_stream(df: pd.DataFrame, s3_source: pd.DataFrame, copies: int, rng: np.random.Generator) -> pd.DataFrame:
    """Lengthen the evaluation phase with ``copies - 1`` tenant-bootstrap replicates of S3.

    Replicate ``j`` is shifted by ``j`` times the S3 duration, so the stream
    keeps its history and warm-up and gains evaluation windows (needed for
    long label delays, experiment E6).
    """
    if copies <= 1 or s3_source.empty:
        return df
    span = float(s3_source["t"].max() - s3_source["t"].min()) + 1e-6
    parts = [df]
    for j in range(1, copies):
        rep = org_bootstrap(s3_source, rng)
        parts.append(rep.assign(t=rep["t"] + j * span))
    return pd.concat(parts, ignore_index=True).sort_values("t", kind="mergesort").reset_index(drop=True)


def drift_time(data: dict, df: pd.DataFrame) -> float | None:
    """Time of the change point of a drift scenario, or ``None`` without drift."""
    if data.get("source", "synthetic") == "synthetic":
        cfg = SyntheticConfig.from_dict(data.get("synthetic"))
        return cfg.drift_at * cfg.hours if cfg.drift else None
    spec = data.get("drift") or {}
    return change_time(df, float(spec.get("at", 0.3))) if spec.get("type") else None


def _run_stream(stream: int, data: dict, configs: list[RunConfig], seed: int) -> pd.DataFrame:
    df, risk = build_stream(data, stream, seed)
    s1 = df[df["phase"] == "S1"]
    change = drift_time(data, df)
    out = []
    for cfg in configs:
        settings = SimSettings.from_dict(cfg.settings)
        b0 = fixed_threshold_from_labels(s1["s"].to_numpy(), s1["y"].to_numpy(), settings.beta)
        res = simulate(df, get_method(cfg.method, **cfg.method_overrides), settings, b0_tau=b0, risk_model=risk)
        if res.empty:
            continue
        res.insert(0, "stream", stream)
        res.insert(0, "config_id", cfg.config_id)
        for key in RECORDED_SETTINGS:
            res[key] = getattr(settings, key)
        if change is not None:  # the window contains or follows the change point
            res["after_drift"] = (res["t_start"] + settings.window_hours) > change
        for key, value in cfg.factors.items():
            res[key] = value
        out.append(res)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def run_configs(configs: list[RunConfig], n_streams: int, seed: int, jobs: int = 1) -> pd.DataFrame:
    """Simulate every configuration on ``n_streams`` paired streams."""
    groups: dict[str, list[RunConfig]] = {}
    for cfg in configs:
        groups.setdefault(cfg.data_signature(), []).append(cfg)
    parts = []
    for sig, cfgs in groups.items():
        data = json.loads(sig)
        res = Parallel(n_jobs=jobs)(delayed(_run_stream)(k, data, cfgs, seed) for k in range(n_streams))
        parts.extend(r for r in res if not r.empty)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def environment() -> dict:
    """Versions and code revision stored with every result (reproducibility)."""
    import platform
    import subprocess
    from importlib.metadata import PackageNotFoundError, version

    info = {"python": platform.python_version(), "platform": platform.platform()}
    for pkg in ("soc-autoclose-risk-control", "numpy", "scipy", "pandas", "scikit-learn", "lightgbm", "joblib"):
        try:
            info[pkg] = version(pkg)
        except PackageNotFoundError:
            info[pkg] = None
    try:
        root = Path(__file__).resolve().parents[3]
        rev = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"], capture_output=True, text=True, timeout=5
        )
        if rev.returncode == 0:
            info["git_commit"] = rev.stdout.strip()
            info["git_dirty"] = bool(dirty.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def load_experiment(name: str, config_dir: str | Path) -> tuple[dict, dict]:
    config_dir = Path(config_dir)
    base = load_yaml(config_dir / "default.yaml")
    exp = load_yaml(config_dir / "experiments" / f"{name}.yaml")
    return base, exp


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run one experiment (E1-E7).")
    ap.add_argument("--exp", required=True, help="e1 ... e7")
    ap.add_argument("--profile", choices=("quick", "full", "main"), default="quick")
    ap.add_argument("--config-dir", default="configs")
    ap.add_argument("--table", default=None, help="scored table (real data); default: synthetic streams")
    ap.add_argument("--streams", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. settings.beta=0.02")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)

    base, exp = load_experiment(a.exp, a.config_dir)
    run = base.pop("run", {})
    if a.profile == "quick":
        base = deep_merge(base, run.get("quick_overrides", {}))
    base = deep_merge(base, parse_overrides(a.set))
    if a.table:
        base["data"] = {k: v for k, v in base.get("data", {}).items() if k != "synthetic"}
        base["data"].update(source="table", path=str(a.table))
        exp = dict(exp)
        exp["data"] = {k: v for k, v in (exp.get("data") or {}).items() if k != "synthetic"}
        exp["grid"] = exp.get("table_grid") or {
            prof: {k: v for k, v in (g or {}).items() if not k.startswith("data.synthetic.")}
            for prof, g in (exp.get("grid") or {}).items()
        }
    else:
        keep = ("source", "synthetic")
        base["data"] = {k: v for k, v in base.get("data", {}).items() if k in keep}
        exp = dict(exp)
        exp["data"] = {k: v for k, v in (exp.get("data") or {}).items() if k in keep}
    configs = expand(exp, a.profile, base)
    n_streams = a.streams or (exp.get("streams") or {}).get(a.profile) or run.get("streams", {}).get(a.profile, 10)
    seed = a.seed if a.seed is not None else run.get("seed", 2026)

    tag = a.profile + (f"-{Path(a.table).name.split('.')[0]}" if a.table else "")
    out_dir = Path(a.out) / a.exp / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    runs = run_configs(configs, n_streams, seed, a.jobs)
    if runs.empty:
        raise SystemExit("no results: check the data and the grid")
    factor_cols = sorted({k for c in configs for k in c.factors})
    delta = float(base.get("settings", {}).get("delta", 0.10))
    summary = summarize(runs, ["config_id", "method", *factor_cols], delta=delta, seed=seed)
    order = {m: i for i, m in enumerate(exp["methods"])}
    summary = summary.sort_values(
        ["method", *factor_cols], key=lambda c: c.map(order) if c.name == "method" else c, na_position="first"
    ).reset_index(drop=True)
    save_table(runs, out_dir / "runs.parquet")
    summary.to_csv(out_dir / "summary.csv", index=False)
    resolved = {
        "experiment": a.exp,
        "profile": a.profile,
        "streams": n_streams,
        "seed": seed,
        "table": a.table,
        "description": exp.get("description"),
        "hypothesis": exp.get("hypothesis"),
        "configs": [c.__dict__ for c in configs],
        "elapsed_seconds": round(time.time() - started, 1),
        "environment": environment(),
    }
    (out_dir / "config.json").write_text(json.dumps(resolved, indent=2, default=str), encoding="utf-8")
    if not a.no_figures:
        _figures(runs, summary, exp, out_dir, delta, base)
    cols = ["method", *factor_cols, "viol_in_rate", "viol_in_cp_hi", "viol_dep_rate", "rel_automation_mean"]
    if "worst_group_viol_in_rate" in summary.columns:
        cols.append("worst_group_viol_in_rate")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary[[c for c in cols if c in summary.columns]].round(3).to_string(index=False))
    print(f"\nsaved to {out_dir} in {resolved['elapsed_seconds']} s")


def _figures(runs: pd.DataFrame, summary: pd.DataFrame, exp: dict, out_dir: Path, delta: float, base: dict) -> None:
    fig_dir = out_dir / "figures"
    title = f"{exp.get('name', '').upper()}: {exp.get('description', '')}"
    plot_validity_automation(summary, fig_dir / "validity_vs_automation.png", delta, title)
    if "settings.budget" in summary.columns and summary["settings.budget"].nunique() > 1:
        plot_frontier(summary, "settings.budget", fig_dir / "automation_vs_budget.png", title)
    spec = exp.get("plot_windows")
    if spec:
        beta = float(base.get("settings", {}).get("beta", 0.05))
        by = spec.get("by") if isinstance(spec, dict) else None
        if by and by not in runs.columns:  # e.g. a synthetic factor on table data
            by = next((c for c in runs.columns if c.startswith("data.") and "drift" in c), None)
        if by:
            for level, part in runs.groupby(runs[by].astype(str)):
                plot_windows(part, fig_dir / f"risk_by_window_{level}.png", beta, title=f"{title} [{level}]")
        else:
            plot_windows(runs, fig_dir / "risk_by_window.png", beta, title=title)


if __name__ == "__main__":
    main()
