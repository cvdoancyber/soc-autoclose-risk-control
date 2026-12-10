"""Lệnh dòng lệnh: chấm điểm một bảng đã chuẩn bị (incident của GUIDE hoặc đơn vị cấp alert).

Cách dùng::

    python -m autoclose.scorers.train --table data/processed/guide_incidents.parquet \\
        --scorer gbm --out data/processed/guide_scored_gbm.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ..data.guide import feature_columns
from ..data.io import load_table, save_json, save_table
from .base import SCORERS, fit_scorer, score_table


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Fit một scorer trên S1 và thêm s, m cho mọi đơn vị.")
    ap.add_argument("--table", required=True)
    ap.add_argument("--scorer", choices=SCORERS, default="gbm")
    ap.add_argument("--calibration", choices=("isotonic", "platt"), default="isotonic")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    df = load_table(a.table)
    feats = feature_columns(df)
    scorer = fit_scorer(df, feats, kind=a.scorer, calibration=a.calibration)
    scored, report = score_table(df, scorer)
    path = save_table(scored, a.out)
    save_json(report, Path(path).with_name(Path(path).name.split(".")[0] + "_report.json"))
    print(f"đã ghi {path}: {report}")


if __name__ == "__main__":
    main()
