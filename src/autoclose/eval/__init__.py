"""Metrics, statistical tests and figures."""

from .metrics import summarize
from .stats import (
    binom_test_greater,
    clopper_pearson,
    cluster_bootstrap_ci,
    holm,
    one_window_per_stream,
    paired_wilcoxon,
    simultaneous_cp_lower,
)

__all__ = [
    "binom_test_greater",
    "clopper_pearson",
    "cluster_bootstrap_ci",
    "holm",
    "one_window_per_stream",
    "paired_wilcoxon",
    "simultaneous_cp_lower",
    "summarize",
]
