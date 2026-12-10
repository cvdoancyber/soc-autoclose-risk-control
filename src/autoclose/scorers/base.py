"""Fit một scorer trên S1, calibrate xác suất của nó, chấm điểm mọi đơn vị.

Score ``s`` quyết định auto-close; xác suất đã calibrate ``m`` điều khiển audit
chủ động và estimator doubly robust. Cả hai chỉ fit trên S1 (không gồm tenant
giữ lại) và được đóng băng cho closed loop:

* 80% đầu của S1 theo thời gian dùng để huấn luyện mô hình;
* 20% cuối dùng để fit một ánh xạ isotonic (hoặc Platt) từ ``s`` sang ``m``.

``score_table`` còn lưu ``s_degraded`` và ``m_degraded``: đầu ra của cùng mô hình
đã đóng băng khi các feature quan trọng nhất của nó bị làm hỏng (hoán vị giữa
các đơn vị). Drift của scorer suy giảm trong thực nghiệm E4 thay chúng vào sau
điểm thay đổi.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCORERS = ("logistic", "gbm", "rule")


def _gbm():
    if importlib.util.find_spec("lightgbm") is not None:
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            verbose=-1,
        )
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05)


@dataclass
class FittedScorer:
    kind: str
    features: list[str]
    model: object | None
    calibrator: object
    rule_column: str | None = None

    def score(self, df: pd.DataFrame) -> np.ndarray:
        if self.kind == "rule":
            return df[self.rule_column].to_numpy(dtype=float)
        x = df[self.features].to_numpy(dtype=float)
        return self.model.predict_proba(x)[:, 1]

    def probability(self, s: np.ndarray) -> np.ndarray:
        if isinstance(self.calibrator, IsotonicRegression):
            m = self.calibrator.predict(s)
        else:
            m = self.calibrator.predict_proba(_logit(s)[:, None])[:, 1]
        return np.clip(m, 1e-6, 1 - 1e-6)


def _logit(s: np.ndarray) -> np.ndarray:
    s = np.clip(np.asarray(s, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(s / (1 - s))


def fit_scorer(
    df: pd.DataFrame,
    features: list[str],
    kind: str = "gbm",
    calibration: str = "isotonic",
    rule_column: str = "det_rate_max",
    train_frac: float = 0.8,
) -> FittedScorer:
    """Fit trên các đơn vị của S1 không bị giữ lại; xem docstring của module."""
    if kind not in SCORERS:
        raise ValueError(f"scorer không hợp lệ {kind!r}")
    s1 = df[(df["phase"] == "S1") & ~df.get("heldout", pd.Series(False, index=df.index)).astype(bool)]
    s1 = s1.sort_values("t", kind="mergesort")
    cut = int(train_frac * len(s1))
    fit_part, cal_part = s1.iloc[:cut], s1.iloc[cut:]
    if fit_part["y"].nunique() < 2 or cal_part["y"].nunique() < 2:
        raise ValueError("S1 cần có cả hai lớp trong phần huấn luyện và phần calibration")
    model = None
    if kind == "logistic":
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    elif kind == "gbm":
        model = _gbm()
    if model is not None:
        model.fit(fit_part[features].to_numpy(dtype=float), fit_part["y"].to_numpy())
    fitted = FittedScorer(kind, list(features), model, None, rule_column if kind == "rule" else None)
    s_cal = fitted.score(cal_part)
    if calibration == "isotonic":
        cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(s_cal, cal_part["y"])
    elif calibration == "platt":
        cal = LogisticRegression().fit(_logit(s_cal)[:, None], cal_part["y"])
    else:
        raise ValueError("calibration phải là 'isotonic' hoặc 'platt'")
    fitted.calibrator = cal
    return fitted


def feature_importance(df: pd.DataFrame, scorer: FittedScorer, n_max: int = 20000, seed: int = 0) -> pd.Series:
    """Permutation importance (mức giảm AUROC) trên phần calibration của S1."""
    if scorer.kind == "rule":
        return pd.Series({scorer.rule_column: 1.0})
    s1 = df[(df["phase"] == "S1") & ~df.get("heldout", pd.Series(False, index=df.index)).astype(bool)]
    s1 = s1.sort_values("t", kind="mergesort")
    part = s1.iloc[int(0.8 * len(s1)) :]
    if len(part) > n_max:
        part = part.sample(n_max, random_state=seed)
    if part["y"].nunique() < 2:
        return pd.Series(0.0, index=scorer.features)
    rng = np.random.default_rng(seed)
    base = roc_auc_score(part["y"], scorer.score(part))
    drops = {}
    for col in scorer.features:
        shuffled = part.copy()
        shuffled[col] = rng.permutation(shuffled[col].to_numpy())
        drops[col] = base - roc_auc_score(part["y"], scorer.score(shuffled))
    return pd.Series(drops).sort_values(ascending=False)


def degraded_scores(
    df: pd.DataFrame, scorer: FittedScorer, top_k: int = 3, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Score và xác suất của mô hình đã đóng băng khi ``top_k`` feature quan trọng nhất bị hoán vị."""
    importance = feature_importance(df, scorer, seed=seed)
    top = [c for c in importance.index[:top_k] if importance[c] > 0] or list(importance.index[:1])
    rng = np.random.default_rng(seed)
    corrupted = df.copy()
    for col in top:
        corrupted[col] = rng.permutation(corrupted[col].to_numpy())
    s = scorer.score(corrupted)
    return s, scorer.probability(s), top


def score_table(df: pd.DataFrame, scorer: FittedScorer, degrade_top_k: int = 3) -> tuple[pd.DataFrame, dict]:
    """Thêm ``s``, ``m`` (và các phiên bản suy giảm) cho mọi đơn vị; báo cáo chất lượng trên S2."""
    out = df.copy()
    out["s"] = scorer.score(out)
    out["m"] = scorer.probability(out["s"].to_numpy())
    corrupted_features: list[str] = []
    if degrade_top_k > 0:
        out["s_degraded"], out["m_degraded"], corrupted_features = degraded_scores(out, scorer, degrade_top_k)
    s2 = out[(out["phase"] == "S2") & ~out.get("heldout", pd.Series(False, index=out.index)).astype(bool)]
    report = {"scorer": scorer.kind, "n_features": len(scorer.features), "degraded_features": corrupted_features}
    if s2["y"].nunique() == 2:
        report.update(
            auroc_s2=float(roc_auc_score(s2["y"], s2["s"])),
            auprc_s2=float(average_precision_score(s2["y"], s2["s"])),
            brier_m_s2=float(brier_score_loss(s2["y"], s2["m"])),
            ece_m_s2=expected_calibration_error(s2["y"].to_numpy(), s2["m"].to_numpy()),
        )
        if "s_degraded" in s2.columns:
            report["auroc_s2_degraded"] = float(roc_auc_score(s2["y"], s2["s_degraded"]))
    return out, report


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    err = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            err += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(err)
