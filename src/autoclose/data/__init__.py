"""Data sources: GUIDE, alert-level datasets, a SOC lab and a synthetic generator.

Every source is turned into the same canonical table: one row per decision
unit (an incident for GUIDE, an alert for alert-level data) with

``t``      decision time in hours since the start of the data,
``org``    tenant identifier,
``phase``  S1 (scorer training), S2 (warm-up), S3 (closed-loop evaluation),
``y``      label used as ground truth (1 = true incident),
feature columns, and after scoring ``s`` (score) and ``m`` (calibrated
probability).
"""

from .synthetic import QUALITY_PRESETS, SyntheticConfig, SyntheticRiskModel, generate_synthetic

__all__ = ["QUALITY_PRESETS", "SyntheticConfig", "SyntheticRiskModel", "generate_synthetic"]
