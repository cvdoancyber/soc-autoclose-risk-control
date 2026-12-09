"""Tables and hypothesis tests from saved experiment results.

For every result directory ``results/<exp>/<tag>/`` that holds the runs
(``runs.parquet`` or ``runs.csv.gz``) and ``summary.csv`` this writes
``report.md`` with

* a validity table: in-window violation frequency with its cluster-bootstrap
  interval, the one-window-per-stream Clopper-Pearson upper bound and the
  binomial p-value of "frequency <= delta", Holm-adjusted over the certified
  methods of the experiment;
* an automation table (relative to the oracle), audit rate, missed true
  incidents and analyst load;
* the paired comparisons listed under ``compare`` in the experiment file:
  per-stream means of a metric for two arms, paired Wilcoxon signed-rank
  test and a bootstrap interval for the median difference, Holm-adjusted
  over the comparisons of the experiment;
* the verdict of every pre-registered criterion listed under ``criteria``
  (see ``evaluate_criteria``);
* for drift experiments, the number of windows after the change point until
  the deployment violation rate is back under ``delta``.

Usage::

    python -m autoclose.eval.report --results results --config-dir configs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_yaml
from ..data.io import load_table
from .metrics import recovery_windows
from .stats import binom_test_greater, cluster_bootstrap_ci, holm, paired_wilcoxon, simultaneous_cp_lower

FNR_CLAIMS = ("p1", "p2", "p2_dr", "p3", "p4")
"""Methods that certify the FNR; their in-window FNR violations are tested."""
FOR_CLAIMS = ("b3", "p1_for")
"""Methods that certify the false-omission rate; their FOR violations are tested."""


def _fmt(x, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return ""
    if isinstance(x, (float, np.floating)):
        return f"{x:.{nd}f}"
    return str(x)


def markdown_table(df: pd.DataFrame, nd: int = 3) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(_fmt(row[c], nd) for c in cols) + " |")
    return "\n".join(lines)


def factor_columns(summary: pd.DataFrame) -> list[str]:
    return [c for c in summary.columns if c.startswith(("settings.", "data.", "method."))]


def validity_table(summary: pd.DataFrame, delta: float) -> pd.DataFrame:
    """In-window violations.

    ``p_binom`` is the one-sided binomial p-value of "violation frequency <=
    delta" on one window per stream (FOR violations for FOR claims). For
    methods with a claim it is also Holm-adjusted over those methods; for
    baselines a small p-value shows a violation (H1).
    """
    factors = factor_columns(summary)
    method = summary["method"]
    claim = np.where(method.isin(FNR_CLAIMS), "FNR", np.where(method.isin(FOR_CLAIMS), "FOR", "none"))
    out = summary[["method", *factors]].copy()
    out["claim"] = claim
    out["fnr_viol"] = summary["viol_in_rate"]
    out["ci_lo"] = summary["viol_in_lo"]
    out["ci_hi"] = summary["viol_in_hi"]
    out["k/n"] = summary["viol_in_k"].astype(int).astype(str) + "/" + summary["viol_in_n"].astype(int).astype(str)
    out["cp_upper"] = summary["viol_in_cp_hi"]
    if "viol_for_in_rate" in summary.columns:
        out["for_viol"] = summary["viol_for_in_rate"]
    p_for = summary["viol_for_in_p"] if "viol_for_in_p" in summary.columns else pd.Series(np.nan, index=summary.index)
    p = np.where(claim == "FOR", p_for, summary["viol_in_p"]).astype(float)
    tested = (claim != "none") & np.isfinite(p)
    adj = np.full(p.shape, np.nan)
    if tested.any():
        adj[tested] = holm(p[tested])
    out["p_binom"] = p
    out["p_holm"] = adj
    out["verdict"] = np.where(
        tested,
        np.where(adj < 0.05, "claim violated", "claim holds"),
        np.where(p < 0.05, "violates delta", "violation not shown"),
    )
    out["fnr_viol_dep"] = summary["viol_dep_rate"]
    return out


def automation_table(summary: pd.DataFrame) -> pd.DataFrame:
    factors = factor_columns(summary)
    cols = {
        "rel_automation_mean": "auto/oracle",
        "automation_mean": "auto-closed",
        "audit_rate_mean": "audit rate",
        "missed_per_1000_mean": "missed/1000",
        "load_per_day_mean": "load/day",
    }
    out = summary[["method", *factors, *cols]].rename(columns=cols)
    if "worst_group_viol_in_rate" in summary.columns:
        out["worst-group viol"] = summary["worst_group_viol_in_rate"]
    return out


def _select(runs: pd.DataFrame, spec) -> tuple[pd.DataFrame, dict]:
    spec = {"method": spec} if isinstance(spec, str) else dict(spec)
    mask = np.ones(len(runs), dtype=bool)
    for key, value in spec.items():
        col = runs[key]
        mask &= col.isna().to_numpy() if value is None else (col == value).to_numpy()
    return runs[mask], spec


def paired_comparison(runs: pd.DataFrame, cmp: dict, factors: list[str]) -> pd.DataFrame:
    """Per-stream paired test of ``metric`` between arms ``a`` and ``b``."""
    metric = cmp.get("metric", "rel_automation")
    data = runs
    for key, value in (cmp.get("where") or {}).items():
        if key not in data.columns:
            return pd.DataFrame()
        data = data[data[key] == value]
    A, sa = _select(data, cmp["a"])
    B, sb = _select(data, cmp["b"])
    if A.empty or B.empty:
        return pd.DataFrame()
    free = [f for f in factors if f not in sa and f not in sb]
    shared = [f for f in free if A[f].notna().all() and B[f].notna().all()]
    a_only = [f for f in free if A[f].notna().any() and B[f].isna().all()]
    b_only = [f for f in free if B[f].notna().any() and A[f].isna().all()]
    ga = A.groupby(shared + a_only + ["stream"], dropna=False)[metric].mean().rename("a").reset_index()
    gb = B.groupby(shared + b_only + ["stream"], dropna=False)[metric].mean().rename("b").reset_index()
    joined = ga.merge(gb, on=shared + ["stream"], how="inner")
    rows = []
    keys = shared + a_only + b_only
    groups = joined.groupby(keys, dropna=False) if keys else [((), joined)]
    for key, part in groups:
        key = key if isinstance(key, tuple) else (key,)
        stat, p = paired_wilcoxon(part["a"].to_numpy(), part["b"].to_numpy())
        diff = (part["a"] - part["b"]).to_numpy(dtype=float)
        _, ci_lo, ci_hi = cluster_bootstrap_ci(diff, np.arange(diff.size), stat=np.median, seed=0)
        rows.append(
            {
                "a": json.dumps(sa),
                "b": json.dumps(sb),
                "metric": metric,
                **dict(zip(keys, key)),
                "n_streams": int(len(part)),
                "mean_a": float(part["a"].mean()),
                "mean_b": float(part["b"].mean()),
                "median_diff": float(np.median(diff)) if diff.size else np.nan,
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "p": p,
            }
        )
    return pd.DataFrame(rows)


def drift_recovery(runs: pd.DataFrame, delta: float) -> pd.DataFrame:
    if "after_drift" not in runs.columns or not runs["after_drift"].any():
        return pd.DataFrame()
    factors = [c for c in runs.columns if c.startswith(("settings.", "data.", "method."))]
    out = []
    for key, part in runs.groupby(["method", *factors], dropna=False):
        change = int(part.loc[part["after_drift"].astype(bool), "window"].min())
        rec = recovery_windows(part, change, ["method"], delta)
        row = dict(zip(["method", *factors], key if isinstance(key, tuple) else (key,)))
        row["change_window"] = change
        row["recovery_windows"] = rec["recovery_windows"].iloc[0]
        row["windows_above"] = rec["windows_above"].iloc[0]
        row["viol_dep_after"] = float(part.loc[part["after_drift"].astype(bool), "viol_dep"].mean())
        out.append(row)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
# pre-registered criteria
# --------------------------------------------------------------------------


def _claim_counts(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """One-window-per-stream violation counts of each row's own claim (FNR or FOR)."""
    k = rows["viol_in_k"].to_numpy(dtype=float).copy()
    n = rows["viol_in_n"].to_numpy(dtype=float).copy()
    if "viol_for_in_k" in rows.columns:
        is_for = rows["method"].isin(FOR_CLAIMS).to_numpy()
        k[is_for] = rows.loc[is_for, "viol_for_in_k"].to_numpy(dtype=float)
        n[is_for] = rows.loc[is_for, "viol_for_in_n"].to_numpy(dtype=float)
    return k, n


def _filter(df: pd.DataFrame, where: dict | None) -> pd.DataFrame:
    """Rows matching ``where``; ``settings.x`` falls back to the recorded column ``x``."""
    for key, value in (where or {}).items():
        col = key if key in df.columns else key.split(".", 1)[-1]
        if col not in df.columns:
            return df.iloc[0:0]
        if isinstance(value, float):
            df = df[np.isclose(pd.to_numeric(df[col], errors="coerce"), value)]
        else:
            df = df[df[col] == value]
    return df


def _label(row: pd.Series, factors: list[str]) -> str:
    parts = [str(row["method"])] + [f"{f}={row[f]}" for f in factors if pd.notna(row.get(f))]
    return ", ".join(parts)


def criterion_baselines_violate(c: dict, summary: pd.DataFrame, delta: float, **_) -> tuple[str, str]:
    details, shown_most = [], []
    for m in c["methods"]:
        rows = summary[summary["method"] == m]
        if rows.empty:
            return "not evaluable", f"no results for {m}"
        p = np.array([binom_test_greater(int(k), int(n), delta) for k, n in zip(rows["viol_in_k"], rows["viol_in_n"])])
        shown = int((p < 0.05).sum())
        shown_most.append(shown > len(rows) / 2)
        details.append(f"{m}: violation shown in {shown}/{len(rows)} configurations")
    verdict = "rejected" if not any(shown_most) else "supported"
    return verdict, "; ".join(details)


def criterion_simultaneous_validity(c: dict, summary: pd.DataFrame, delta: float, **_) -> tuple[str, str]:
    rows = summary[summary["method"].isin(c["methods"])]
    if rows.empty:
        return "not evaluable", "no results"
    k, n = _claim_counts(rows)
    ok = n > 0
    lower = simultaneous_cp_lower(k[ok], n[ok], 0.95)
    worst = int(np.argmax(lower))
    label = _label(rows[ok].iloc[worst], factor_columns(summary))
    verdict = "rejected" if (lower > delta).any() else "supported"
    return verdict, (
        f"{int(ok.sum())} configurations; largest simultaneous lower bound {lower[worst]:.3f} "
        f"({label}) vs delta {delta}"
    )


def criterion_automation_at_least(c: dict, runs: pd.DataFrame, **_) -> tuple[str, str]:
    part = _filter(runs[runs["method"] == c["method"]], c.get("where"))
    if part.empty:
        return "not evaluable", f"no runs match {c.get('where')}"
    per_stream = part.groupby("stream")["rel_automation"].mean()
    med, lo, hi = cluster_bootstrap_ci(per_stream.to_numpy(), per_stream.index.to_numpy(), stat=np.median)
    verdict = "rejected" if med < c["min_ratio"] else "supported"
    return verdict, f"median auto-closed share / oracle {med:.3f} (95% CI {lo:.3f}-{hi:.3f}) vs {c['min_ratio']}"


def budget_reductions(runs: pd.DataFrame, a: str, b: str, metric: str = "automation") -> pd.DataFrame:
    """Audit savings of arm ``a`` over arm ``b`` at equal automation, per stream and budget of ``b``.

    For every stream, the automation of ``b`` at budget ``x`` is matched on the
    automation-versus-budget curve of ``a`` (made nondecreasing, linearly
    interpolated); the reduction is ``1 - x_a / x``. Targets below the
    lowest budget of ``a`` use that budget (a conservative saving); targets
    that ``a`` never reaches are counted as no saving.
    """
    if "budget" not in runs.columns:
        return pd.DataFrame()
    budget_factors = ("settings.budget", "settings.pi_min", "settings.pi_min_ratio")
    factors = [f for f in runs.columns if f.startswith(("settings.", "data.")) and f not in budget_factors]
    sub = runs[runs["method"].isin([a, b])]
    keys = [f for f in factors if sub[f].notna().all()]
    curves = sub.groupby(["method", *keys, "stream", "budget"], dropna=False)[metric].mean()
    out = []
    table = curves.reset_index().rename(columns={"budget": "settings.budget"})
    for gkey, g in table.groupby([*keys, "stream"], dropna=False):
        ca = g[g["method"] == a].sort_values("settings.budget")
        cb = g[g["method"] == b].sort_values("settings.budget")
        if len(ca) < 2 or cb.empty:
            continue
        xa = ca["settings.budget"].to_numpy(dtype=float)
        ya = np.maximum.accumulate(ca[metric].to_numpy(dtype=float))
        for x, y in zip(cb["settings.budget"].to_numpy(dtype=float), cb[metric].to_numpy(dtype=float)):
            if x <= 0 or not np.isfinite(y):
                continue
            if y <= ya[0]:
                x_needed = xa[0]
            elif y > ya[-1]:
                x_needed = np.inf
            else:
                j = int(np.searchsorted(ya, y, side="left"))
                x0, x1, y0, y1 = xa[j - 1], xa[j], ya[j - 1], ya[j]
                x_needed = x1 if y1 == y0 else x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            red = 1.0 - x_needed / x if np.isfinite(x_needed) else 0.0
            gkey_t = gkey if isinstance(gkey, tuple) else (gkey,)
            out.append({**dict(zip([*keys, "stream"], gkey_t)), "budget": x, "reduction": red})
    return pd.DataFrame(out)


def criterion_budget_reduction(c: dict, runs: pd.DataFrame, **_) -> tuple[str, str]:
    a_rows = _filter(runs[runs["method"] == c["a"]], c.get("a_where"))
    b_rows = runs[runs["method"] == c["b"]]
    red = budget_reductions(pd.concat([a_rows, b_rows]), c["a"], c["b"])
    if red.empty:
        return "not evaluable", "needs at least two audit budgets for both arms"
    med, lo, hi = cluster_bootstrap_ci(red["reduction"].to_numpy(), red["stream"].to_numpy(), stat=np.median)
    rejected = med < c["min_reduction"] or lo <= 0.0
    return ("rejected" if rejected else "supported"), (
        f"median audit reduction of {c['a']} vs {c['b']} at equal automation {med:.3f} "
        f"(95% CI {lo:.3f}-{hi:.3f}) vs {c['min_reduction']}"
    )


def criterion_deployment_violation_at_most(c: dict, summary: pd.DataFrame, delta: float, **_) -> tuple[str, str]:
    col = c.get("scenario")
    if col not in summary.columns:
        col = next((f for f in factor_columns(summary) if "drift" in f and "ramp" not in f), None)
    if col is None:
        return "not evaluable", "no drift scenario column"
    limit = float(c.get("multiplier", 2.0)) * delta
    details, exceeded = [], 0
    rows = summary[(summary["method"] == c["method"]) & summary[col].notna()]
    for scen, part in rows.groupby(col):
        over = int((part["viol_dep_rate"] > limit).sum())
        exceeded += over > len(part) / 2
        details.append(f"{scen}: {over}/{len(part)} configurations above {limit:.2f}")
    if not details:
        return "not evaluable", f"no results for {c['method']}"
    n_scen = len(details)
    verdict = "rejected" if exceeded > n_scen / 2 else "supported"
    return verdict, "; ".join(details)


def criterion_paired_significant(c: dict, runs: pd.DataFrame, summary: pd.DataFrame, **_) -> tuple[str, str]:
    table = paired_comparison(runs, c["compare"], factor_columns(summary))
    if table.empty:
        return "not evaluable", "comparison has no paired streams"
    table["p_holm"] = holm(table["p"].to_numpy(dtype=float))
    better = (
        table["mean_a"] < table["mean_b"] if c.get("direction", "less") == "less" else table["mean_a"] > table["mean_b"]
    )
    hits = int(((table["p_holm"] < 0.05) & better).sum())
    verdict = "supported" if hits > len(table) / 2 else "rejected"
    return verdict, f"significant in the expected direction in {hits}/{len(table)} configurations (Holm, 5%)"


CRITERIA = {
    "baselines_violate": criterion_baselines_violate,
    "simultaneous_validity": criterion_simultaneous_validity,
    "automation_at_least": criterion_automation_at_least,
    "budget_reduction": criterion_budget_reduction,
    "deployment_violation_at_most": criterion_deployment_violation_at_most,
    "paired_significant": criterion_paired_significant,
}


def evaluate_criteria(exp: dict, runs: pd.DataFrame, summary: pd.DataFrame, delta: float) -> pd.DataFrame:
    """Verdict of every criterion of the experiment file ("supported", "rejected", "not evaluable")."""
    rows = []
    for c in exp.get("criteria") or []:
        fn = CRITERIA.get(c.get("type"))
        if fn is None:
            verdict, detail = "not evaluable", f"unknown criterion type {c.get('type')!r}"
        else:
            verdict, detail = fn(c, runs=runs, summary=summary, delta=delta)
        rows.append(
            {
                "id": c.get("id", c.get("type")),
                "verdict": verdict,
                "detail": detail,
                "rule": " ".join(str(c.get("rule", "")).split()),
            }
        )
    return pd.DataFrame(rows)


def report_directory(path: Path, exp: dict) -> str:
    runs = load_table(path / "runs.parquet")
    summary = pd.read_csv(path / "summary.csv")
    meta = json.loads((path / "config.json").read_text(encoding="utf-8"))
    delta = float(meta["configs"][0]["settings"].get("delta", 0.10)) if meta.get("configs") else 0.10
    factors = factor_columns(summary)
    parts = [
        f"# {meta['experiment'].upper()} ({meta['profile']}{', ' + str(meta['table']) if meta.get('table') else ''})",
        "",
        str(exp.get("description", "")),
        "",
        f"Streams: {meta['streams']}, seed: {meta['seed']}, delta: {delta}.",
        "",
    ]
    if exp.get("hypothesis"):
        parts += ["**Hypothesis.** " + " ".join(str(exp["hypothesis"]).split()), ""]
    crit = evaluate_criteria(exp, runs, summary, delta)
    if not crit.empty:
        parts += [
            "## Pre-registered criteria",
            "",
            "Verdicts are computed from this run; quick runs are smoke tests, not evidence.",
            "",
            markdown_table(crit),
            "",
        ]
    parts += ["## Validity (in-window FNR <= beta)", "", markdown_table(validity_table(summary, delta)), ""]
    parts += ["## Automation and workload", "", markdown_table(automation_table(summary)), ""]
    comps = [paired_comparison(runs, cmp, factors) for cmp in exp.get("compare") or []]
    comps = [c for c in comps if not c.empty]
    if comps:
        table = pd.concat(comps, ignore_index=True)
        table["p_holm"] = holm(table["p"].to_numpy(dtype=float))
        parts += ["## Paired comparisons (Wilcoxon signed-rank over streams, Holm)", "", markdown_table(table, 4), ""]
    rec = drift_recovery(runs, delta)
    if not rec.empty:
        parts += ["## Recovery after the change point", "", markdown_table(rec), ""]
    figs = sorted((path / "figures").glob("*.png")) if (path / "figures").exists() else []
    if figs:
        parts += ["## Figures", ""] + [f"![{f.stem}](figures/{f.name})" for f in figs] + [""]
    text = "\n".join(parts)
    (path / "report.md").write_text(text, encoding="utf-8")
    return text


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Write report.md for every saved experiment result.")
    ap.add_argument("--results", default="results")
    ap.add_argument("--config-dir", default="configs")
    a = ap.parse_args(argv)
    root = Path(a.results)
    index = ["# Results", ""]
    for path in sorted(p.parent for p in root.glob("*/*/summary.csv")):
        exp_name = path.parent.name
        exp_file = Path(a.config_dir) / "experiments" / f"{exp_name}.yaml"
        exp = load_yaml(exp_file) if exp_file.exists() else {}
        report_directory(path, exp)
        index.append(f"- [{exp_name} / {path.name}]({path.relative_to(root).as_posix()}/report.md)")
        print(f"wrote {path / 'report.md'}")
    (root / "README.md").write_text("\n".join(index) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
