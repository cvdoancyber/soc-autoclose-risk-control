"""Lệnh dòng lệnh: dựng bảng chuẩn cho một nguồn dữ liệu cấp alert (E7).

Ví dụ::

    python -m autoclose.data.prepare_alerts aitads --root data/raw/ait-ads \\
        --windows data/raw/ait-ads/attack_windows.csv --out data/processed/aitads.parquet

    # leave-one-scenario-out: mỗi kịch bản được giữ lại một bảng
    python -m autoclose.data.prepare_alerts aitads --root data/raw/ait-ads \\
        --windows data/raw/ait-ads/attack_windows.csv --holdout-scenario fox \\
        --out data/processed/aitads_fox.parquet

    python -m autoclose.data.prepare_alerts lab --alerts data/raw/lab/alerts.json \\
        --attack-log data/raw/lab/attacks.csv --out data/processed/lab.parquet

    python -m autoclose.data.prepare_alerts alert-set --alerts data/raw/dedale.jsonl \\
        --field time=timestamp --field label=is_attack --field rule_id=rule.id \\
        --out data/processed/dedale.parquet
"""

from __future__ import annotations

import argparse

from .aitads import load_aitads
from .alert_sets import load_alert_set
from .io import save_table
from .lab import load_lab


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Chuẩn bị một bảng dữ liệu cấp alert.")
    sub = ap.add_subparsers(dest="source", required=True)
    a1 = sub.add_parser("aitads")
    a1.add_argument("--root", required=True)
    a1.add_argument("--windows", required=True, help="file CSV có các cột scenario,start,end")
    a1.add_argument("--holdout-scenario", default=None, help="chia theo kiểu leave-one-scenario-out")
    a2 = sub.add_parser("lab")
    a2.add_argument("--alerts", nargs="+", required=True)
    a2.add_argument("--attack-log", required=True)
    a3 = sub.add_parser("alert-set")
    a3.add_argument("--alerts", nargs="+", required=True)
    a3.add_argument("--field", action="append", default=[], help="column=dotted.path; cần có time và label")
    for p in (a1, a2, a3):
        p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.source == "aitads":
        table = load_aitads(a.root, a.windows, holdout_scenario=a.holdout_scenario)
    elif a.source == "lab":
        table = load_lab(a.alerts, a.attack_log)
    else:
        fields = dict(item.split("=", 1) for item in a.field)
        table = load_alert_set(a.alerts, fields, label_field="label")
    path = save_table(table, a.out)
    print(f"đã ghi {path}: {len(table)} alert, tỷ lệ dương {table['y'].mean():.3f}")


if __name__ == "__main__":
    main()
