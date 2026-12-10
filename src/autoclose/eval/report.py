"""Bảng và kiểm định giả thuyết từ các kết quả thực nghiệm đã lưu.

Với mỗi thư mục kết quả ``results/<exp>/<tag>/`` có runs (``runs.parquet`` hoặc
``runs.csv.gz``) và ``summary.csv``, module này ghi ``report.md`` gồm

* bảng tính hợp lệ: tần suất vi phạm trong window kèm khoảng cluster bootstrap,
  cận trên Clopper-Pearson trên một window mỗi stream và p-value nhị thức của
  "tần suất <= delta", hiệu chỉnh Holm trên các phương pháp có chứng nhận của
  thực nghiệm;
* bảng automation (so với oracle), audit rate, incident thật bị bỏ sót và tải
  của analyst;
* các so sánh theo cặp liệt kê dưới ``compare`` trong file thực nghiệm: trung
  bình theo stream của một chỉ số cho hai nhánh, kiểm định Wilcoxon signed-rank
  theo cặp và khoảng bootstrap cho trung vị của hiệu, hiệu chỉnh Holm trên các
  so sánh của thực nghiệm;
* kết luận cho từng tiêu chí đăng ký trước liệt kê dưới ``criteria`` (xem
  ``evaluate_criteria``);
* với thực nghiệm drift, số window sau điểm thay đổi đến khi tỷ lệ deployment
  violation trở lại dưới ``delta``.

Cách dùng::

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

SUPPORTED, REJECTED, NOT_EVALUABLE = "ủng hộ", "bác bỏ", "chưa đánh giá được"
"""Các kết luận có thể có của một tiêu chí đăng ký trước."""

FNR_CLAIMS = ("p1", "p2", "p2_dr", "p3", "p4")
"""Các phương pháp chứng nhận FNR; kiểm định vi phạm FNR trong window của chúng."""
FOR_CLAIMS = ("b3", "p1_for")
"""Các phương pháp chứng nhận false-omission rate; kiểm định vi phạm FOR của chúng."""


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
    """Vi phạm trong window.

    ``p_binom`` là p-value nhị thức một phía của "tần suất vi phạm <= delta" trên
    một window mỗi stream (vi phạm FOR với các bảo đảm về FOR). Với các phương pháp
    có bảo đảm, nó còn được hiệu chỉnh Holm trên các phương pháp đó; với baseline,
    p-value nhỏ cho thấy có vi phạm (H1).
    """
    factors = factor_columns(summary)
    method = summary["method"]
    claim = np.where(method.isin(FNR_CLAIMS), "FNR", np.where(method.isin(FOR_CLAIMS), "FOR", "không"))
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
    tested = (claim != "không") & np.isfinite(p)
    adj = np.full(p.shape, np.nan)
    if tested.any():
        adj[tested] = holm(p[tested])
    out["p_binom"] = p
    out["p_holm"] = adj
    out["verdict"] = np.where(
        tested,
        np.where(adj < 0.05, "bảo đảm bị vi phạm", "bảo đảm giữ được"),
        np.where(p < 0.05, "vi phạm delta", "chưa thấy vi phạm"),
    )
    out["fnr_viol_dep"] = summary["viol_dep_rate"]
    return out


def automation_table(summary: pd.DataFrame) -> pd.DataFrame:
    factors = factor_columns(summary)
    cols = {
        "rel_automation_mean": "auto/oracle",
        "automation_mean": "tỷ lệ auto-close",
        "audit_rate_mean": "audit rate",
        "missed_per_1000_mean": "bỏ sót/1000",
        "load_per_day_mean": "tải/ngày",
    }
    out = summary[["method", *factors, *cols]].rename(columns=cols)
    if "worst_group_viol_in_rate" in summary.columns:
        out["vi phạm nhóm xấu nhất"] = summary["worst_group_viol_in_rate"]
    return out


def _select(runs: pd.DataFrame, spec) -> tuple[pd.DataFrame, dict]:
    spec = {"method": spec} if isinstance(spec, str) else dict(spec)
    mask = np.ones(len(runs), dtype=bool)
    for key, value in spec.items():
        col = runs[key]
        mask &= col.isna().to_numpy() if value is None else (col == value).to_numpy()
    return runs[mask], spec


def paired_comparison(runs: pd.DataFrame, cmp: dict, factors: list[str]) -> pd.DataFrame:
    """Kiểm định theo cặp trên từng stream cho ``metric`` giữa hai nhánh ``a`` và ``b``."""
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
# tiêu chí đăng ký trước
# --------------------------------------------------------------------------


def _claim_counts(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Số vi phạm trên một window mỗi stream theo chính bảo đảm của từng dòng (FNR hoặc FOR)."""
    k = rows["viol_in_k"].to_numpy(dtype=float).copy()
    n = rows["viol_in_n"].to_numpy(dtype=float).copy()
    if "viol_for_in_k" in rows.columns:
        is_for = rows["method"].isin(FOR_CLAIMS).to_numpy()
        k[is_for] = rows.loc[is_for, "viol_for_in_k"].to_numpy(dtype=float)
        n[is_for] = rows.loc[is_for, "viol_for_in_n"].to_numpy(dtype=float)
    return k, n


def _filter(df: pd.DataFrame, where: dict | None) -> pd.DataFrame:
    """Các dòng khớp ``where``; ``settings.x`` dùng cột đã ghi ``x`` nếu không có cột yếu tố."""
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
            return NOT_EVALUABLE, f"không có kết quả cho {m}"
        p = np.array([binom_test_greater(int(k), int(n), delta) for k, n in zip(rows["viol_in_k"], rows["viol_in_n"])])
        shown = int((p < 0.05).sum())
        shown_most.append(shown > len(rows) / 2)
        details.append(f"{m}: thấy vi phạm ở {shown}/{len(rows)} cấu hình")
    verdict = REJECTED if not any(shown_most) else SUPPORTED
    return verdict, "; ".join(details)


def criterion_simultaneous_validity(c: dict, summary: pd.DataFrame, delta: float, **_) -> tuple[str, str]:
    rows = summary[summary["method"].isin(c["methods"])]
    if rows.empty:
        return NOT_EVALUABLE, "không có kết quả"
    k, n = _claim_counts(rows)
    ok = n > 0
    lower = simultaneous_cp_lower(k[ok], n[ok], 0.95)
    worst = int(np.argmax(lower))
    label = _label(rows[ok].iloc[worst], factor_columns(summary))
    verdict = REJECTED if (lower > delta).any() else SUPPORTED
    return verdict, (
        f"{int(ok.sum())} cấu hình; cận dưới đồng thời lớn nhất {lower[worst]:.3f} ({label}) so với delta {delta}"
    )


def criterion_automation_at_least(c: dict, runs: pd.DataFrame, **_) -> tuple[str, str]:
    part = _filter(runs[runs["method"] == c["method"]], c.get("where"))
    if part.empty:
        return NOT_EVALUABLE, f"không có lần chạy nào khớp {c.get('where')}"
    per_stream = part.groupby("stream")["rel_automation"].mean()
    med, lo, hi = cluster_bootstrap_ci(per_stream.to_numpy(), per_stream.index.to_numpy(), stat=np.median)
    verdict = REJECTED if med < c["min_ratio"] else SUPPORTED
    return verdict, f"trung vị tỷ lệ auto-close / oracle {med:.3f} (CI 95% {lo:.3f}-{hi:.3f}) so với {c['min_ratio']}"


def budget_reductions(runs: pd.DataFrame, a: str, b: str, metric: str = "automation") -> pd.DataFrame:
    """Mức tiết kiệm audit của nhánh ``a`` so với nhánh ``b`` ở cùng automation, theo stream và budget của ``b``.

    Với mỗi stream, automation của ``b`` ở budget ``x`` được đối chiếu trên đường
    automation theo budget của ``a`` (làm cho không giảm, nội suy tuyến tính); mức
    giảm là ``1 - x_a / x``. Mức cần đạt nằm dưới budget nhỏ nhất của ``a`` thì dùng
    budget đó (tiết kiệm bảo thủ); mức mà ``a`` không bao giờ đạt được tính là không
    tiết kiệm.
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
        return NOT_EVALUABLE, "cần ít nhất hai audit budget cho cả hai nhánh"
    med, lo, hi = cluster_bootstrap_ci(red["reduction"].to_numpy(), red["stream"].to_numpy(), stat=np.median)
    rejected = med < c["min_reduction"] or lo <= 0.0
    return (REJECTED if rejected else SUPPORTED), (
        f"trung vị mức giảm audit của {c['a']} so với {c['b']} ở cùng automation {med:.3f} "
        f"(95% CI {lo:.3f}-{hi:.3f}) vs {c['min_reduction']}"
    )


def criterion_deployment_violation_at_most(c: dict, summary: pd.DataFrame, delta: float, **_) -> tuple[str, str]:
    col = c.get("scenario")
    if col not in summary.columns:
        col = next((f for f in factor_columns(summary) if "drift" in f and "ramp" not in f), None)
    if col is None:
        return NOT_EVALUABLE, "không có cột kịch bản drift"
    limit = float(c.get("multiplier", 2.0)) * delta
    details, exceeded = [], 0
    rows = summary[(summary["method"] == c["method"]) & summary[col].notna()]
    for scen, part in rows.groupby(col):
        over = int((part["viol_dep_rate"] > limit).sum())
        exceeded += over > len(part) / 2
        details.append(f"{scen}: {over}/{len(part)} cấu hình vượt {limit:.2f}")
    if not details:
        return NOT_EVALUABLE, f"không có kết quả cho {c['method']}"
    n_scen = len(details)
    verdict = REJECTED if exceeded > n_scen / 2 else SUPPORTED
    return verdict, "; ".join(details)


def criterion_paired_significant(c: dict, runs: pd.DataFrame, summary: pd.DataFrame, **_) -> tuple[str, str]:
    table = paired_comparison(runs, c["compare"], factor_columns(summary))
    if table.empty:
        return NOT_EVALUABLE, "phép so sánh không có stream ghép cặp"
    table["p_holm"] = holm(table["p"].to_numpy(dtype=float))
    better = (
        table["mean_a"] < table["mean_b"] if c.get("direction", "less") == "less" else table["mean_a"] > table["mean_b"]
    )
    hits = int(((table["p_holm"] < 0.05) & better).sum())
    verdict = SUPPORTED if hits > len(table) / 2 else REJECTED
    return verdict, f"có ý nghĩa theo chiều kỳ vọng ở {hits}/{len(table)} cấu hình (Holm, 5%)"


CRITERIA = {
    "baselines_violate": criterion_baselines_violate,
    "simultaneous_validity": criterion_simultaneous_validity,
    "automation_at_least": criterion_automation_at_least,
    "budget_reduction": criterion_budget_reduction,
    "deployment_violation_at_most": criterion_deployment_violation_at_most,
    "paired_significant": criterion_paired_significant,
}


def evaluate_criteria(exp: dict, runs: pd.DataFrame, summary: pd.DataFrame, delta: float) -> pd.DataFrame:
    """Kết luận cho từng tiêu chí trong file thực nghiệm ("ủng hộ", "bác bỏ", "chưa đánh giá được")."""
    rows = []
    for c in exp.get("criteria") or []:
        fn = CRITERIA.get(c.get("type"))
        if fn is None:
            verdict, detail = NOT_EVALUABLE, f"loại tiêu chí không hợp lệ {c.get('type')!r}"
        else:
            verdict, detail = fn(c, runs=runs, summary=summary, delta=delta)
        rows.append(
            {
                "tiêu chí": c.get("id", c.get("type")),
                "kết luận": verdict,
                "chi tiết": detail,
                "quy tắc": " ".join(str(c.get("rule", "")).split()),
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
        f"Số stream: {meta['streams']}, seed: {meta['seed']}, delta: {delta}.",
        "",
    ]
    if exp.get("hypothesis"):
        parts += ["**Giả thuyết.** " + " ".join(str(exp["hypothesis"]).split()), ""]
    crit = evaluate_criteria(exp, runs, summary, delta)
    if not crit.empty:
        parts += [
            "## Tiêu chí đăng ký trước",
            "",
            "Kết luận tính từ lần chạy này; profile quick chỉ để kiểm tra chạy được, không phải bằng chứng.",
            "",
            markdown_table(crit),
            "",
        ]
    parts += ["## Tính hợp lệ (FNR trong window <= beta)", "", markdown_table(validity_table(summary, delta)), ""]
    parts += ["## Automation và khối lượng công việc", "", markdown_table(automation_table(summary)), ""]
    comps = [paired_comparison(runs, cmp, factors) for cmp in exp.get("compare") or []]
    comps = [c for c in comps if not c.empty]
    if comps:
        table = pd.concat(comps, ignore_index=True)
        table["p_holm"] = holm(table["p"].to_numpy(dtype=float))
        parts += ["## So sánh theo cặp (Wilcoxon signed-rank trên các stream, Holm)", "", markdown_table(table, 4), ""]
    rec = drift_recovery(runs, delta)
    if not rec.empty:
        parts += ["## Phục hồi sau điểm thay đổi", "", markdown_table(rec), ""]
    figs = sorted((path / "figures").glob("*.png")) if (path / "figures").exists() else []
    if figs:
        parts += ["## Hình", ""] + [f"![{f.stem}](figures/{f.name})" for f in figs] + [""]
    text = "\n".join(parts)
    (path / "report.md").write_text(text, encoding="utf-8")
    return text


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Ghi report.md cho mọi kết quả thực nghiệm đã lưu.")
    ap.add_argument("--results", default="results")
    ap.add_argument("--config-dir", default="configs")
    a = ap.parse_args(argv)
    root = Path(a.results)
    index = ["# Kết quả", ""]
    for path in sorted(p.parent for p in root.glob("*/*/summary.csv")):
        exp_name = path.parent.name
        exp_file = Path(a.config_dir) / "experiments" / f"{exp_name}.yaml"
        exp = load_yaml(exp_file) if exp_file.exists() else {}
        report_directory(path, exp)
        index.append(f"- [{exp_name} / {path.name}]({path.relative_to(root).as_posix()}/report.md)")
        print(f"đã ghi {path / 'report.md'}")
    (root / "README.md").write_text("\n".join(index) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
