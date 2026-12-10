"""Mở rộng mô tả thực nghiệm (YAML) thành các cấu hình chạy cụ thể.

Khóa của grid
-------------
``settings.<field>``         thiết lập mô phỏng (``SimSettings``)
``data.<path>``              tùy chọn dữ liệu, ví dụ ``data.synthetic.drift``
``method.<field>``           tùy chọn phương pháp (``MethodSpec``)
``<key>@m1,m2``              yếu tố chỉ áp dụng cho phương pháp m1, m2
``<key1>+<key2>``            yếu tố ghép cặp: giá trị là các cặp, thay đổi cùng nhau

Một profile cũng có thể chứa một danh sách các grid như vậy (ví dụ thay đổi
từng yếu tố một cho ablation); các cấu hình của chúng được gộp lại. Profile
không có grid chỉ chạy giá trị mặc định (cấu hình chính).

Các cấu hình trở nên giống hệt nhau (một yếu tố không áp dụng cho một phương
pháp) chỉ chạy một lần. Quy tắc ``skip`` loại bỏ các tổ hợp, ví dụ một phương
pháp có chứng nhận nhưng không có audit.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from itertools import product

from ..config import deep_merge, set_path
from ..sim.methods import METHODS


@dataclass
class RunConfig:
    config_id: str
    method: str
    method_overrides: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    data: dict = field(default_factory=dict)
    factors: dict = field(default_factory=dict)

    def data_signature(self) -> str:
        return json.dumps(self.data, sort_keys=True, default=str)


def _assign(key: str, value, method: str, settings: dict, data: dict, overrides: dict, factors: dict) -> None:
    key, _, only = key.partition("@")
    if only and method not in only.split(","):
        factors[key] = None
        return
    factors[key] = value
    if key.startswith("settings."):
        set_path(settings, key[len("settings.") :], value)
    elif key.startswith("data."):
        set_path(data, key[len("data.") :], value)
    elif key.startswith("method."):
        overrides[key[len("method.") :]] = value
    else:
        raise ValueError(f"khóa grid {key!r} phải bắt đầu bằng settings., data. hoặc method.")


def _matches(rule: dict, method: str, factors: dict) -> bool:
    return all((method == v) if k == "method" else (factors.get(k) == v) for k, v in rule.items())


def expand(exp: dict, profile: str, base: dict | None = None) -> list[RunConfig]:
    grid = (exp.get("grid") or {}).get(profile) or {}
    if isinstance(grid, list):
        out: dict[str, RunConfig] = {}
        for sub in grid:
            for cfg in _expand_one(exp, sub or {}, base or {}):
                if cfg.config_id in out:  # điểm dùng chung (ví dụ giá trị mặc định): giữ mọi nhãn yếu tố
                    known = out[cfg.config_id].factors
                    known.update({k: v for k, v in cfg.factors.items() if known.get(k) is None})
                else:
                    out[cfg.config_id] = cfg
        return list(out.values())
    return _expand_one(exp, grid, base or {})


def _expand_one(exp: dict, grid: dict, base: dict) -> list[RunConfig]:
    keys = list(grid)
    values = [grid[k] if isinstance(grid[k], list) else [grid[k]] for k in keys]
    configs: dict[str, RunConfig] = {}
    for combo in product(*values) if keys else [()]:
        for method in exp["methods"]:
            settings = deep_merge(base.get("settings", {}), exp.get("settings", {}))
            data = deep_merge(base.get("data", {}), exp.get("data", {}))
            overrides = dict((exp.get("method_overrides") or {}).get(method, {}))
            factors: dict = {}
            for key, value in zip(keys, combo):
                if "+" in key.partition("@")[0]:
                    names, _, only = key.partition("@")
                    for name, v in zip(names.split("+"), value):
                        _assign(f"{name}@{only}" if only else name, v, method, settings, data, overrides, factors)
                else:
                    _assign(key, value, method, settings, data, overrides, factors)
            if any(_matches(rule, method, factors) for rule in exp.get("skip") or []):
                continue
            spec = METHODS.get(method)
            if spec is not None:  # ghi đè bằng đúng giá trị mặc định của phương pháp thì không thay đổi gì
                overrides = {k: v for k, v in overrides.items() if getattr(spec, k, object()) != v}
            sig = json.dumps([method, overrides, settings, data], sort_keys=True, default=str)
            if sig not in configs:
                cid = hashlib.sha1(sig.encode()).hexdigest()[:10]
                configs[sig] = RunConfig(cid, method, overrides, settings, data, factors)
    return list(configs.values())
