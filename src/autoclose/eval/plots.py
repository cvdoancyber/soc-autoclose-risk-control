"""Hình cho các thực nghiệm (matplotlib, không phụ thuộc thư viện định dạng)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def plot_validity_automation(summary: pd.DataFrame, path: str | Path, delta: float, title: str = "") -> Path:
    """Tần suất vi phạm trong window (trục x) so với automation tương đối với oracle (trục y)."""
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for method, part in summary.groupby("method", sort=True):
        xerr = [part["viol_in_rate"] - part["viol_in_lo"], part["viol_in_hi"] - part["viol_in_rate"]]
        ax.errorbar(part["viol_in_rate"], part["rel_automation_mean"], xerr=xerr, fmt="o", capsize=3, label=method)
    ax.axvline(delta, color="grey", linestyle="--", linewidth=1)
    ax.text(delta, ax.get_ylim()[1], " delta", va="top", color="grey")
    ax.set_xlabel("tần suất vi phạm trong window")
    ax.set_ylabel("tỷ lệ auto-close / oracle")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, path)


def plot_frontier(summary: pd.DataFrame, x: str, path: str | Path, title: str = "") -> Path:
    """Automation tương đối với oracle theo một yếu tố (ví dụ audit budget)."""
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for method, part in summary.groupby("method", sort=True):
        part = part.groupby(x, as_index=False)["rel_automation_mean"].mean().sort_values(x)
        ax.plot(part[x], part["rel_automation_mean"], marker="o", label=method)
    ax.set_xlabel(x)
    ax.set_ylabel("tỷ lệ auto-close / oracle")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, path)


def plot_windows(runs: pd.DataFrame, path: str | Path, beta: float, y: str = "risk_dep", title: str = "") -> Path:
    """Deployment risk trung bình theo window, theo phương pháp (thực nghiệm drift)."""
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for method, part in runs.groupby("method", sort=True):
        curve = part.groupby("window")[y].mean()
        ax.plot(curve.index, curve.values, marker="o", label=method)
    ax.axhline(beta, color="grey", linestyle="--", linewidth=1)
    ax.set_xlabel("window")
    ax.set_ylabel(y)
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, path)


def _save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
