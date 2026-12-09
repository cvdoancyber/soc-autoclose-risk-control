"""Experiment configuration, grid expansion and the command-line runner."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from autoclose.config import deep_merge, get_path, parse_overrides, set_path
from autoclose.data.io import load_table
from autoclose.eval.stats import clopper_pearson, holm, one_window_per_stream
from autoclose.experiments import expand
from autoclose.experiments.run import load_experiment, main

ROOT = Path(__file__).resolve().parents[1]


def test_overrides_and_nested_paths():
    out = parse_overrides(["settings.beta=0.02", "data.synthetic.drift=scorer", "data.drift=null"])
    assert out == {"settings": {"beta": 0.02}, "data": {"synthetic": {"drift": "scorer"}, "drift": None}}
    d = {"data": {"drift": None}}
    set_path(d, "data.drift.type", "prevalence")  # replaces a null level
    assert get_path(d, "data.drift.type") == "prevalence"
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}}) == {"a": {"b": 3, "c": 2}}


def test_grid_restriction_zip_and_dedupe():
    exp = {
        "methods": ["b1", "p1", "p2"],
        "grid": {
            "quick": {
                "settings.budget+settings.pi_min": [[0.02, 0.01], [0.05, 0.025]],
                "method.bound@p1": ["hoeffding", "betting"],
            }
        },
        "skip": [{"method": "b1", "settings.budget": 0.05}],
    }
    configs = expand(exp, "quick", {"settings": {"beta": 0.05}})
    by_method = pd.Series([c.method for c in configs]).value_counts()
    # b1: bound does not apply (deduplicated), budget 0.05 skipped -> 1
    # p1: 2 budgets x 2 bounds -> 4; p2: 2 budgets -> 2
    assert by_method.to_dict() == {"p1": 4, "p2": 2, "b1": 1}
    p2 = [c for c in configs if c.method == "p2"]
    assert {(c.settings["budget"], c.settings["pi_min"]) for c in p2} == {(0.02, 0.01), (0.05, 0.025)}
    assert all(c.settings["beta"] == 0.05 for c in configs)
    assert len({c.config_id for c in configs}) == len(configs)
    p1 = [c for c in configs if c.method == "p1"]
    # betting is P1's default, so its override is dropped; the factor label stays
    assert {c.method_overrides.get("bound", "betting") for c in p1} == {"hoeffding", "betting"}
    assert {c.factors["method.bound"] for c in p1} == {"hoeffding", "betting"}


def test_every_shipped_experiment_expands():
    for name in ("e1", "e2", "e3", "e4", "e5", "e6", "e7", "ablations"):
        base, exp = load_experiment(name, ROOT / "configs")
        for profile in ("quick", "full", "main"):
            configs = expand(exp, profile, base)
            assert configs, (name, profile)
            assert {c.method for c in configs} == set(exp["methods"]), (name, profile)


def test_holm_and_clopper_pearson():
    adj = holm([0.01, 0.04, 0.03])
    assert adj[0] == pytest.approx(0.03) and adj[2] == pytest.approx(0.06) and adj[1] == pytest.approx(0.06)
    lo, hi = clopper_pearson(0, 20, 0.95, side="upper")
    assert lo == 0.0 and hi == pytest.approx(1 - 0.05 ** (1 / 20))


def test_one_window_per_stream_is_seeded():
    runs = pd.DataFrame({"stream": [0, 0, 0, 1, 1], "window": [0, 1, 2, 0, 1], "viol_in": [0, 1, 0, 1, 1]})
    a = one_window_per_stream(runs, seed=3)
    b = one_window_per_stream(runs, seed=3)
    assert len(a) == 2 and a.equals(b)


def test_runner_end_to_end(tmp_path):
    exp = {
        "name": "tiny",
        "description": "end-to-end check",
        "methods": ["b1", "p1", "oracle"],
        "grid": {"quick": {"settings.budget": [0.0, 0.05]}},
    }
    cfg_dir = tmp_path / "configs"
    (cfg_dir / "experiments").mkdir(parents=True)
    base = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    base["run"]["quick_overrides"]["data"]["synthetic"].update(hours=120, rate_per_hour=120)
    (cfg_dir / "default.yaml").write_text(yaml.safe_dump(base), encoding="utf-8")
    (cfg_dir / "experiments" / "tiny.yaml").write_text(yaml.safe_dump(exp), encoding="utf-8")
    main(["--exp", "tiny", "--config-dir", str(cfg_dir), "--streams", "2", "--out", str(tmp_path / "res")])
    out = tmp_path / "res" / "tiny" / "quick"
    runs = load_table(out / "runs.parquet")
    summary = pd.read_csv(out / "summary.csv")
    assert set(runs["method"]) == {"b1", "p1", "oracle"}
    assert set(runs["stream"]) == {0, 1}
    assert len(summary) == 6  # 3 methods x 2 budgets
    no_audit = summary[(summary["method"] == "p1") & (summary["settings.budget"] == 0.0)]
    assert no_audit["automation_mean"].iloc[0] == 0.0  # nothing can be certified without audits
    assert (out / "config.json").exists()
    assert (out / "figures" / "validity_vs_automation.png").exists()
    assert (out / "figures" / "automation_vs_budget.png").exists()


def test_sub_grids_are_pooled():
    exp = {
        "methods": ["p1"],
        "grid": {"full": [{"method.estimator": ["ht", "dr"]}, {"settings.grid_size": [50, 200]}]},
    }
    configs = expand(exp, "full", {"settings": {"grid_size": 200}})
    # ht (default) + dr from the first sub-grid; 50 and 200 from the second, 200 = default ht config
    assert len(configs) == 3
    default = [c for c in configs if not c.method_overrides and c.settings["grid_size"] == 200]
    assert default[0].factors == {"method.estimator": "ht", "settings.grid_size": 200}


def test_extend_stream_adds_evaluation_windows():
    import numpy as np

    from autoclose.experiments.run import extend_stream

    df = pd.DataFrame(
        {"t": np.arange(30, dtype=float), "org": ["a", "b", "c"] * 10, "phase": ["S1"] * 10 + ["S2"] * 5 + ["S3"] * 15}
    )
    s3 = df[df["phase"] == "S3"]
    out = extend_stream(df, s3, 3, np.random.default_rng(0))
    assert (out["phase"] == "S3").sum() == 45
    assert out["t"].max() > df["t"].max() + (s3["t"].max() - s3["t"].min())
    assert out["t"].is_monotonic_increasing


def test_budget_reduction_and_criteria():
    from autoclose.eval.report import budget_reductions, evaluate_criteria

    rows = []
    for stream in range(6):
        for budget in (0.01, 0.02, 0.04):
            rows.append({"method": "p1", "stream": stream, "budget": budget, "automation": 0.2 + 5 * budget})
            # p2 reaches the same automation with half the budget
            rows.append({"method": "p2", "stream": stream, "budget": budget, "automation": 0.2 + 10 * budget})
    runs = pd.DataFrame(rows)
    red = budget_reductions(runs, "p2", "p1")
    assert red["reduction"].median() == pytest.approx(0.5)
    exp = {"criteria": [{"id": "H3", "type": "budget_reduction", "a": "p2", "b": "p1", "min_reduction": 0.3}]}
    verdicts = evaluate_criteria(exp, runs, pd.DataFrame({"method": []}), 0.1)
    assert verdicts["verdict"].iloc[0] == "supported"
