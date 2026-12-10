"""Đọc và ghi bảng: Parquet khi có cài pyarrow, nếu không thì CSV nén gzip."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd


def has_parquet() -> bool:
    return importlib.util.find_spec("pyarrow") is not None


def save_table(df: pd.DataFrame, path: str | Path) -> Path:
    """Lưu ``df``; đuôi file chuyển thành ``.csv.gz`` nếu không dùng được Parquet."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet" and not has_parquet():
        path = path.with_suffix(".csv.gz")
    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)
    return path


def load_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists() and path.suffix == ".parquet":
        alt = path.with_suffix(".csv.gz")
        if alt.exists():
            path = alt
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def save_json(obj: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
