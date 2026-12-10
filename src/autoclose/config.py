"""Cấu hình YAML đơn giản kèm ghi đè từ dòng lệnh bằng khóa có dấu chấm."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict, extra: dict) -> dict:
    """Gộp đệ quy ``extra`` vào một bản sao của ``base``."""
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def set_path(d: dict, dotted: str, value: Any) -> None:
    """Đặt ``d["a"]["b"]["c"] = value`` với ``dotted = "a.b.c"``, tạo các cấp còn thiếu."""
    keys = dotted.split(".")
    cur = d
    for k in keys[:-1]:
        if not isinstance(cur.get(k), dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value


def get_path(d: dict, dotted: str, default: Any = None) -> Any:
    cur = d
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def parse_overrides(items: list[str] | None) -> dict:
    """``["settings.beta=0.02", "data.synthetic.drift=scorer"]`` thành dict lồng nhau (giá trị YAML)."""
    out: dict = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"ghi đè {item!r} không có dạng key=value")
        key, raw = item.split("=", 1)
        set_path(out, key.strip(), yaml.safe_load(raw))
    return out


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}
