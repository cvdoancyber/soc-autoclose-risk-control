"""GUIDE (Microsoft Security Incident Prediction): từ các dòng bằng chứng sang bảng incident.

GUIDE có một dòng cho mỗi bằng chứng, được nhóm thành alert và incident, với
label triage ``IncidentGrade`` (TruePositive, BenignPositive, FalsePositive).
Đơn vị quyết định ở đây là incident ``(OrgId, IncidentId)``.

Quy tắc chống leakage
---------------------
* ``IncidentGrade`` là label; ``ActionGrouped`` và ``ActionGranular`` mô tả việc
  analyst làm sau triage. Không cột nào trong số này là feature.
* Các cột kiểu verdict (``LastVerdict``, ``SuspicionLevel``) mặc định không được
  đọc: không có tài liệu nói chúng có từ lúc nào.
* Feature chỉ dùng bằng chứng có ``Timestamp <= t_dec``, với ``t_dec`` là thời
  điểm bằng chứng đầu tiên cộng ``delta_minutes``.
* Tỷ lệ true-positive của detector và tenant chỉ dùng label của S1, tính theo
  kiểu out-of-fold cho các incident của S1 (xem ``autoclose.features.temporal``).

Cách dùng::

    python -m autoclose.data.guide --train data/raw/GUIDE_Train.csv \\
        --out data/processed/guide_incidents.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..features.temporal import (
    assign_phases,
    heldout_tenants,
    out_of_fold_rate,
    time_blocks,
    top_counts,
    trailing_count,
)
from .io import save_json, save_table

KEY = ["OrgId", "IncidentId"]
DEFAULT_COLUMNS = [
    "OrgId",
    "IncidentId",
    "AlertId",
    "Timestamp",
    "DetectorId",
    "Category",
    "MitreTechniques",
    "IncidentGrade",
    "EntityType",
    "EvidenceRole",
]
LEAKY_COLUMNS = ("IncidentGrade", "ActionGrouped", "ActionGranular")
VERDICT_LIKE = ("LastVerdict", "SuspicionLevel")
NON_FEATURES = {
    "inc",
    "org",
    "incident_id",
    "t",
    "t_first",
    "t_dec",
    "phase",
    "heldout",
    "grade",
    "y",
    "fold",
    "s",
    "m",
    "u_audit",
    "z_delay",
    "main_detector",
    "new_detector",
    "s_degraded",
    "m_degraded",
}


def read_guide(path: str | Path, nrows: int | None = None, columns: list[str] | None = None) -> pd.DataFrame:
    """Đọc bảng bằng chứng với kiểu dữ liệu gọn; parse ``Timestamp`` theo UTC."""
    columns = columns or DEFAULT_COLUMNS
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in ("OrgId", "IncidentId", "Timestamp", "IncidentGrade") if c not in header]
    if missing:
        raise ValueError(f"{path} thiếu các cột GUIDE bắt buộc {missing}")
    cols = [c for c in columns if c in header]
    dtype = {
        "OrgId": "int64",
        "IncidentId": "int64",
        "AlertId": "int64",
        "DetectorId": "int64",
        "Category": "category",
        "IncidentGrade": "category",
        "EntityType": "category",
        "EvidenceRole": "category",
        "MitreTechniques": "object",
    }
    df = pd.read_csv(path, usecols=cols, dtype={k: v for k, v in dtype.items() if k in cols}, nrows=nrows)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True, format="ISO8601")
    return df


def _majority_grade(ev: pd.DataFrame) -> pd.Series:
    counts = ev.groupby(["inc", "IncidentGrade"], observed=True).size().rename("n").reset_index()
    counts = counts.sort_values(["inc", "n"], ascending=[True, False], kind="mergesort")
    return counts.drop_duplicates("inc").set_index("inc")["IncidentGrade"].astype(str)


def build_incident_table(
    ev: pd.DataFrame,
    delta_minutes: float = 15.0,
    fracs: tuple[float, float, float] = (0.4, 0.1, 0.5),
    top_categories: int = 20,
    top_techniques: int = 30,
    top_entities: int = 20,
    bp_as_positive: bool = False,
    heldout_frac: float = 0.2,
    seed: int = 0,
    prior_strength: float = 20.0,
    n_folds: int = 5,
    holdout_detector_frac: float = 0.0,
) -> pd.DataFrame:
    """Gộp các dòng bằng chứng thành một dòng an toàn về leakage cho mỗi incident.

    ``holdout_detector_frac`` mô phỏng một detector được triển khai sau khi huấn
    luyện (kịch bản drift "detector mới" của E4): các incident có detector chính
    thuộc một tập ngẫu nhiên chiếm khoảng tỷ lệ đó số incident bị bỏ khỏi S1 và S2,
    để cả scorer lẫn các rate lịch sử không bao giờ thấy chúng.
    """
    ev = ev.dropna(subset=["IncidentGrade"]).copy()
    ev["inc"] = ev.groupby(KEY, sort=False).ngroup()
    first = ev.groupby("inc")["Timestamp"].min()
    t_dec = first + pd.Timedelta(minutes=delta_minutes)
    ev["t_dec"] = ev["inc"].map(t_dec)
    pre = ev[ev["Timestamp"] <= ev["t_dec"]]

    inc = pre.groupby("inc").agg(
        org=("OrgId", "first"),
        incident_id=("IncidentId", "first"),
        n_evidence=("Timestamp", "size"),
    )
    for col, name in (
        ("AlertId", "n_alerts"),
        ("DetectorId", "n_detectors"),
        ("Category", "n_categories"),
        ("EntityType", "n_entity_types"),
    ):
        if col in pre.columns:
            inc[name] = pre.groupby("inc")[col].nunique()
    inc["t_first"] = first
    inc["t_dec"] = t_dec
    inc["grade"] = _majority_grade(ev)
    positive = {"TruePositive", "BenignPositive"} if bp_as_positive else {"TruePositive"}
    inc["y"] = inc["grade"].isin(positive).astype(int)

    if "DetectorId" in pre.columns:
        main = pre.groupby(["inc", "DetectorId"]).size().rename("n").reset_index()
        main = main.sort_values(["inc", "n"], ascending=[True, False], kind="mergesort").drop_duplicates("inc")
        inc["main_detector"] = main.set_index("inc")["DetectorId"]
    inc["phase"] = assign_phases(inc["t_dec"], fracs)
    inc["new_detector"] = False
    if holdout_detector_frac > 0 and "main_detector" in inc.columns:
        rng = np.random.default_rng(seed + 1)
        share = inc["main_detector"].value_counts(normalize=True)
        order = rng.permutation(share.index.to_numpy())
        chosen = order[np.cumsum(share.loc[order].to_numpy()) <= holdout_detector_frac]
        inc["new_detector"] = inc["main_detector"].isin(chosen)
        inc = inc[~(inc["new_detector"] & (inc["phase"] != "S3"))]
        pre = pre[pre["inc"].isin(inc.index)]
    held = heldout_tenants(inc["org"], heldout_frac, seed)
    inc["heldout"] = inc["org"].isin(held)
    train_inc = set(inc.index[(inc["phase"] == "S1") & ~inc["heldout"]])
    vocab_rows = pre["inc"].isin(train_inc).to_numpy()

    blocks = [inc]
    for col, k, prefix in (
        ("Category", top_categories, "cat"),
        ("EntityType", top_entities, "ent"),
        ("EvidenceRole", 5, "role"),
    ):
        if col in pre.columns:
            blocks.append(top_counts(pre["inc"], pre[col], vocab_rows, k, prefix))
    if "MitreTechniques" in pre.columns:
        mt = pre[["inc", "MitreTechniques"]].dropna()
        mt = mt.assign(tech=mt["MitreTechniques"].astype(str).str.split(";")).explode("tech")
        mt["tech"] = mt["tech"].str.strip()
        mt = mt[mt["tech"] != ""]
        blocks.append(top_counts(mt["inc"], mt["tech"], mt["inc"].isin(train_inc).to_numpy(), top_techniques, "tech"))
    inc = pd.concat(blocks, axis=1)
    count_cols = [c for c in inc.columns if "__" in c]
    inc[count_cols] = inc[count_cols].fillna(0).astype(np.int32)

    inc["hour"] = inc["t_first"].dt.hour
    inc["dow"] = inc["t_first"].dt.dayofweek
    inc["org_volume_24h"] = trailing_count(inc["t_first"], inc["org"], pd.Timedelta(hours=24))

    inc.index.name = "inc"
    inc = inc.reset_index()
    _add_history_rates(inc, pre, prior_strength, n_folds)
    inc["t"] = (inc["t_dec"] - inc["t_dec"].min()).dt.total_seconds() / 3600.0
    return inc.sort_values("t", kind="mergesort").reset_index(drop=True)


def _add_history_rates(inc: pd.DataFrame, pre: pd.DataFrame, strength: float, n_folds: int) -> None:
    """Tỷ lệ true-positive của detector và tenant học trên S1 (out-of-fold cho S1)."""
    train = ((inc["phase"] == "S1") & ~inc["heldout"]).to_numpy()
    prior = float(inc.loc[train, "y"].mean()) if train.any() else 0.5
    fold = np.full(len(inc), -1)
    fold[train] = time_blocks(inc.loc[train, "t_dec"], n_folds)
    inc["org_tp_rate"] = out_of_fold_rate(inc["org"], inc["y"], train, fold, prior, strength)
    if "DetectorId" not in pre.columns:
        inc["det_rate_max"] = prior
        inc["det_rate_mean"] = prior
        return
    pairs = pre[["inc", "DetectorId"]].drop_duplicates()
    pos = pd.Series(np.arange(len(inc)), index=inc["inc"])
    rows = pos.loc[pairs["inc"]].to_numpy()
    rates = out_of_fold_rate(pairs["DetectorId"], inc["y"].to_numpy()[rows], train[rows], fold[rows], prior, strength)
    agg = pd.DataFrame({"inc": pairs["inc"].to_numpy(), "r": rates}).groupby("inc")["r"].agg(["max", "mean"])
    inc["det_rate_max"] = inc["inc"].map(agg["max"]).fillna(prior).to_numpy()
    inc["det_rate_mean"] = inc["inc"].map(agg["mean"]).fillna(prior).to_numpy()


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Các cột số dùng được làm feature của mô hình (không gồm mã định danh và label)."""
    cols = []
    for c in df.columns:
        if c in NON_FEATURES or c in LEAKY_COLUMNS or c in VERDICT_LIKE:
            continue
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]):
            cols.append(c)
    return cols


def prepare_guide(
    train_csv: str | Path,
    out: str | Path,
    nrows: int | None = None,
    **kwargs,
) -> Path:
    """Đọc file CSV huấn luyện của GUIDE, dựng bảng incident và lưu kèm metadata."""
    ev = read_guide(train_csv, nrows=nrows)
    inc = build_incident_table(ev, **kwargs)
    inc = inc.drop(columns=["t_dec"]).assign(t_first=lambda d: d["t_first"].astype(str))
    path = save_table(inc, out)
    meta = {
        "source": str(train_csv),
        "rows_read": int(len(ev)),
        "incidents": int(len(inc)),
        "tenants": int(inc["org"].nunique()),
        "heldout_tenants": int(inc.loc[inc["heldout"], "org"].nunique()),
        "phases": inc["phase"].value_counts().to_dict(),
        "positive_rate": float(inc["y"].mean()),
        "grades": inc["grade"].value_counts().to_dict(),
        "time_span_hours": float(inc["t"].max()),
        "features": feature_columns(inc),
        "options": {k: v for k, v in kwargs.items()},
    }
    save_json(meta, Path(path).with_name(Path(path).name.split(".")[0] + "_meta.json"))
    return path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Dựng bảng incident của GUIDE an toàn về leakage.")
    ap.add_argument("--train", required=True, help="đường dẫn tới GUIDE_Train.csv")
    ap.add_argument("--out", default="data/processed/guide_incidents.parquet")
    ap.add_argument("--nrows", type=int, default=None, help="chỉ đọc các dòng đầu (chạy thử)")
    ap.add_argument("--delta-minutes", type=float, default=15.0)
    ap.add_argument("--bp-as-positive", action="store_true", help="tính BenignPositive là dương")
    ap.add_argument("--heldout-frac", type=float, default=0.2)
    ap.add_argument(
        "--holdout-detector-frac",
        type=float,
        default=0.0,
        help="tỷ lệ incident có detector chính bị giấu khỏi S1/S2 (E4)",
    )
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    path = prepare_guide(
        a.train,
        a.out,
        nrows=a.nrows,
        delta_minutes=a.delta_minutes,
        bp_as_positive=a.bp_as_positive,
        heldout_frac=a.heldout_frac,
        holdout_detector_frac=a.holdout_detector_frac,
        seed=a.seed,
    )
    print(f"đã ghi {path}")


if __name__ == "__main__":
    main()
