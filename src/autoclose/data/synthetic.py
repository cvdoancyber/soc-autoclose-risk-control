"""Synthetic incident streams whose true risk is known exactly.

Scores are drawn from Beta distributions given the label, so the FNR of any
threshold has a closed form. The generator supports tenants with different
prevalence, a diurnal arrival pattern, the three drift scenarios of
experiment E4 (prevalence doubling, a new detector, scorer degradation) and
tenants that only appear in the evaluation phase (experiment E5). A drift
starts at ``drift_at`` (share of the stream) and is abrupt by default; with
``drift_ramp_hours > 0`` it builds up linearly over that many hours (gradual
drift).

The model probability ``m`` is the Bayes posterior of the *pre-drift* model
with the tenant prevalence learned on history, so it becomes misspecified
after a drift, as a deployed model would.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit

QUALITY_PRESETS: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "good": ((5.0, 1.2), (1.2, 5.0)),
    "medium": ((4.0, 1.5), (1.5, 4.0)),
    "poor": ((2.5, 1.8), (1.8, 2.5)),
}
"""Score distributions (true incidents, benign incidents) for scorers of different quality."""


@dataclass
class SyntheticConfig:
    hours: float = 336.0
    rate_per_hour: float = 500.0
    diurnal_amplitude: float = 0.3
    n_orgs: int = 60
    zipf_exponent: float = 1.1
    prevalence: float = 0.35
    org_logit_sd: float = 0.6
    pos_score: tuple[float, float] = (4.0, 1.5)
    neg_score: tuple[float, float] = (1.5, 4.0)
    quality: str | None = None
    model_logit_noise: float = 0.0
    drift: str | None = None
    drift_at: float = 0.65
    drift_ramp_hours: float = 0.0
    prevalence_factor: float = 2.0
    detector_fraction: float = 0.3
    detector_pos_score: tuple[float, float] = (2.0, 2.0)
    scorer_noise: float = 0.3
    new_tenant_fraction: float = 0.0
    new_tenant_logit_shift: float = 1.0
    splits: tuple[float, float, float] = (0.4, 0.1, 0.5)

    def __post_init__(self) -> None:
        for name in ("pos_score", "neg_score", "detector_pos_score", "splits"):
            setattr(self, name, tuple(getattr(self, name)))
        if self.quality is not None:
            self.pos_score, self.neg_score = QUALITY_PRESETS[self.quality]
        if self.drift not in (None, "prevalence", "detector", "scorer"):
            raise ValueError("drift must be None, 'prevalence', 'detector' or 'scorer'")
        if abs(sum(self.splits) - 1.0) > 1e-9:
            raise ValueError("splits must sum to 1")

    @classmethod
    def from_dict(cls, d: dict | None) -> SyntheticConfig:
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown synthetic options {sorted(unknown)}")
        return cls(**d)

    def components(self) -> list[dict]:
        """Score distributions per component: 0 base, 1 new detector, 2 degraded scorer."""
        return [
            {"pos": self.pos_score, "neg": self.neg_score, "noise": 0.0},
            {"pos": self.detector_pos_score, "neg": self.neg_score, "noise": 0.0},
            {"pos": self.pos_score, "neg": self.neg_score, "noise": self.scorer_noise},
        ]


class SyntheticRiskModel:
    """Exact expected FNR of per-incident thresholds over a set of incidents.

    For incidents ``i`` with true-incident probability ``pi1_i`` and component
    ``c_i``, ``R = sum_i pi1_i F_{c_i}(thr_i) / sum_i pi1_i`` where ``F_c`` is the
    score CDF of true incidents in component ``c``.
    """

    def __init__(self, components: list[dict]):
        self.components = components

    def _cdf(self, comp: np.ndarray, thr: np.ndarray, key: str) -> np.ndarray:
        out = np.zeros(comp.shape[0])
        x = np.clip(thr, 0.0, 1.0)
        for c, spec in enumerate(self.components):
            mask = comp == c
            if mask.any():
                a, b = spec[key]
                q = spec["noise"]
                out[mask] = (1.0 - q) * stats.beta.cdf(x[mask], a, b) + q * x[mask]
        return out

    def cdf_pos(self, comp: np.ndarray, thr: np.ndarray) -> np.ndarray:
        """``P(s <= thr | true incident)`` per incident."""
        return self._cdf(comp, thr, "pos")

    def cdf_neg(self, comp: np.ndarray, thr: np.ndarray) -> np.ndarray:
        """``P(s <= thr | benign)`` per incident."""
        return self._cdf(comp, thr, "neg")

    def bind(self, df: pd.DataFrame) -> _BoundRisk:
        return _BoundRisk(self, df["pi1"].to_numpy(dtype=float), df["comp"].to_numpy(dtype=int))


class _BoundRisk:
    def __init__(self, model: SyntheticRiskModel, pi1: np.ndarray, comp: np.ndarray):
        self.model, self.pi1, self.comp = model, pi1, comp

    def fnr(self, idx: np.ndarray, thr: np.ndarray) -> float:
        w = self.pi1[idx]
        den = w.sum()
        if den <= 0:
            return float("nan")
        return float(np.sum(w * self.model.cdf_pos(self.comp[idx], np.asarray(thr, dtype=float))) / den)

    def for_rate(self, idx: np.ndarray, thr: np.ndarray) -> float:
        """Exact false-omission rate: share of true incidents among the auto-closed."""
        thr = np.asarray(thr, dtype=float)
        p1, comp = self.pi1[idx], self.comp[idx]
        closed_pos = p1 * self.model.cdf_pos(comp, thr)
        closed_all = closed_pos + (1.0 - p1) * self.model.cdf_neg(comp, thr)
        den = closed_all.sum()
        return float(closed_pos.sum() / den) if den > 0 else 0.0


def _arrival_times(cfg: SyntheticConfig, rng: np.random.Generator) -> np.ndarray:
    lam_max = cfg.rate_per_hour * (1.0 + cfg.diurnal_amplitude)
    n = rng.poisson(lam_max * cfg.hours)
    t = rng.uniform(0.0, cfg.hours, size=n)
    keep = rng.random(n) < (1.0 + cfg.diurnal_amplitude * np.sin(2 * np.pi * t / 24.0)) / (1.0 + cfg.diurnal_amplitude)
    return np.sort(t[keep])


def generate_synthetic(cfg: SyntheticConfig, seed: int) -> tuple[pd.DataFrame, SyntheticRiskModel]:
    """Draw one stream; return the canonical table and its exact risk model."""
    rng = np.random.default_rng(seed)
    t = _arrival_times(cfg, rng)
    ranks = np.arange(1, cfg.n_orgs + 1, dtype=float)
    org_p = ranks ** (-cfg.zipf_exponent)
    org = rng.choice(cfg.n_orgs, size=t.size, p=org_p / org_p.sum())
    offset = rng.normal(0.0, cfg.org_logit_sd, size=cfg.n_orgs)

    s1_end = cfg.splits[0] * cfg.hours
    s3_start = (cfg.splits[0] + cfg.splits[1]) * cfg.hours
    n_new = int(round(cfg.new_tenant_fraction * cfg.n_orgs))
    new_orgs = rng.choice(cfg.n_orgs, size=n_new, replace=False) if n_new else np.empty(0, int)
    is_new = np.isin(org, new_orgs)
    keep = ~(is_new & (t < s3_start))  # new tenants join at the start of S3
    t, org, is_new = t[keep], org[keep], is_new[keep]
    n = t.size

    base_logit = logit(cfg.prevalence) + offset[org]
    true_logit = base_logit + np.where(is_new, cfg.new_tenant_logit_shift, 0.0)
    pi1 = expit(true_logit)
    t0 = cfg.drift_at * cfg.hours
    if cfg.drift_ramp_hours > 0:
        ramp = np.clip((t - t0) / cfg.drift_ramp_hours, 0.0, 1.0)  # 0 before, 1 when complete
    else:
        ramp = (t >= t0).astype(float)
    comp = np.zeros(n, dtype=int)
    if cfg.drift == "prevalence":
        pi1 = np.where(ramp > 0, np.minimum(pi1 * (1.0 + (cfg.prevalence_factor - 1.0) * ramp), 0.95), pi1)
    elif cfg.drift == "detector":
        comp[rng.random(n) < cfg.detector_fraction * ramp] = 1
    elif cfg.drift == "scorer":
        comp[rng.random(n) < ramp] = 2
    y = (rng.random(n) < pi1).astype(int)

    s = np.empty(n)
    for c, spec in enumerate(cfg.components()):
        for label, key in ((1, "pos"), (0, "neg")):
            mask = (comp == c) & (y == label)
            s[mask] = rng.beta(*spec[key], size=int(mask.sum()))
        noisy = (comp == c) & (rng.random(n) < spec["noise"])
        s[noisy] = rng.random(int(noisy.sum()))

    # pre-drift Bayes posterior; tenants unseen in history get the global prior
    prior = expit(np.where(is_new, logit(cfg.prevalence), base_logit))
    sc = np.clip(s, 1e-9, 1 - 1e-9)
    f1 = stats.beta.pdf(sc, *cfg.pos_score)
    f0 = stats.beta.pdf(sc, *cfg.neg_score)
    m = prior * f1 / (prior * f1 + (1 - prior) * f0)
    if cfg.model_logit_noise > 0:
        m = expit(logit(np.clip(m, 1e-9, 1 - 1e-9)) + rng.normal(0, cfg.model_logit_noise, n))
    m = np.clip(m, 1e-6, 1 - 1e-6)

    phase = np.where(t < s1_end, "S1", np.where(t < s3_start, "S2", "S3"))
    df = pd.DataFrame(
        {
            "t": t,
            "org": org.astype(str),
            "phase": phase,
            "s": s,
            "m": m,
            "y": y,
            "pi1": pi1,
            "comp": comp,
            "new_tenant": is_new,
            "u_audit": rng.random(n),
            "z_delay": rng.standard_normal(n),
        }
    )
    return df, SyntheticRiskModel(cfg.components())
