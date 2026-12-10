import json

import numpy as np
import pandas as pd
import pytest

from autoclose.data.alerts import build_alert_table, get_path, label_by_windows, load_jsonl
from autoclose.data.guide import build_incident_table, feature_columns, prepare_guide, read_guide
from autoclose.data.io import load_table
from autoclose.data.lab import label_from_attack_log
from autoclose.features import out_of_fold_rate, trailing_count
from autoclose.scorers import fit_scorer, score_table

GRADES = ["TruePositive", "BenignPositive", "FalsePositive"]


def guide_like(rng: np.random.Generator, n_incidents: int = 400) -> pd.DataFrame:
    """Bảng bằng chứng nhỏ có các cột của GUIDE và cấu trúc thực tế."""
    rows = []
    start = pd.Timestamp("2024-06-01T00:00:00Z")
    for k in range(n_incidents):
        org = int(rng.integers(0, 12))
        grade = GRADES[int(rng.choice(3, p=[0.35, 0.43, 0.22]))]
        t0 = start + pd.Timedelta(minutes=float(k * 30 + rng.integers(0, 20)))
        det = int(rng.integers(0, 6)) + (10 if grade == "TruePositive" else 0) * int(rng.random() < 0.7)
        for j in range(int(rng.integers(1, 5))):
            rows.append(
                {
                    "Id": len(rows),
                    "OrgId": org,
                    "IncidentId": k,
                    "AlertId": k * 10 + j,
                    "Timestamp": (t0 + pd.Timedelta(minutes=2 * j)).isoformat().replace("+00:00", "Z"),
                    "DetectorId": det + j,
                    "Category": ["InitialAccess", "Execution", "Exfiltration", "Impact"][int(rng.integers(0, 4))],
                    "MitreTechniques": "T1078;T1566" if grade == "TruePositive" else "",
                    "IncidentGrade": grade,
                    "EntityType": ["User", "Ip", "File"][int(rng.integers(0, 3))],
                    "EvidenceRole": ["Related", "Impacted"][int(rng.integers(0, 2))],
                    "ActionGrouped": "ContainAccount" if grade == "TruePositive" else "",
                    "ActionGranular": "",
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def guide_csv(tmp_path, rng):
    df = guide_like(rng)
    path = tmp_path / "GUIDE_Train.csv"
    df.to_csv(path, index=False)
    return path, df


def test_incident_table_has_one_row_per_incident(guide_csv):
    path, raw = guide_csv
    inc = build_incident_table(read_guide(path), heldout_frac=0.0)
    assert len(inc) == raw.groupby(["OrgId", "IncidentId"]).ngroups
    truth = raw.groupby("IncidentId")["IncidentGrade"].agg(lambda g: g.mode().iat[0])
    np.testing.assert_array_equal(inc.set_index("incident_id")["grade"].sort_index(), truth.sort_index())
    assert set(inc["phase"]) == {"S1", "S2", "S3"}
    assert abs((inc["phase"] == "S1").mean() - 0.4) < 0.02


def test_features_ignore_evidence_after_the_decision_time(guide_csv, tmp_path):
    path, raw = guide_csv
    base = build_incident_table(read_guide(path), heldout_frac=0.0)
    late = raw.copy()
    extra = late.groupby("IncidentId").head(1).copy()
    extra["Timestamp"] = (pd.to_datetime(extra["Timestamp"]) + pd.Timedelta(hours=3)).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    extra["Category"] = "Impact"
    extra["DetectorId"] = 999
    path2 = tmp_path / "late.csv"
    pd.concat([late, extra]).to_csv(path2, index=False)
    changed = build_incident_table(read_guide(path2), heldout_frac=0.0)
    feats = [c for c in feature_columns(base) if c in changed.columns]
    pd.testing.assert_frame_equal(base[feats].reset_index(drop=True), changed[feats].reset_index(drop=True))


def test_leaky_columns_are_never_features(guide_csv):
    path, _ = guide_csv
    inc = build_incident_table(read_guide(path, columns=None))
    feats = feature_columns(inc)
    for bad in ("y", "grade", "IncidentGrade", "ActionGrouped", "ActionGranular", "t", "org"):
        assert bad not in feats
    assert "det_rate_max" in feats and "org_volume_24h" in feats


def test_out_of_fold_rates_never_use_a_units_own_label(rng):
    keys = rng.integers(0, 5, 300)
    labels = rng.integers(0, 2, 300).astype(float)
    train = np.r_[np.ones(200, bool), np.zeros(100, bool)]
    fold = np.r_[np.repeat(np.arange(5), 40), np.full(100, -1)]
    base = out_of_fold_rate(keys, labels, train, fold, 0.5)
    flipped = labels.copy()
    flipped[7] = 1 - flipped[7]
    after = out_of_fold_rate(keys, flipped, train, fold, 0.5)
    assert after[7] == base[7]  # bỏ qua label của chính nó
    assert np.any(after[200:] != base[200:])  # nhưng nó cung cấp thông tin cho các đơn vị sau


def test_trailing_count_counts_only_earlier_units():
    t = pd.Series([0.0, 0.5, 2.0, 2.1, 2.1])
    g = pd.Series(["a", "a", "a", "b", "a"])
    np.testing.assert_array_equal(trailing_count(t, g, 1.0), [0, 1, 0, 0, 1])


def test_prepare_guide_writes_table_and_metadata(guide_csv, tmp_path):
    path, _ = guide_csv
    out = prepare_guide(path, tmp_path / "inc.parquet")
    table = load_table(out)
    meta = json.loads((out.parent / "inc_meta.json").read_text())
    assert meta["incidents"] == len(table)
    assert {"t", "org", "phase", "y", "heldout"} <= set(table.columns)


@pytest.mark.parametrize("kind", ["logistic", "gbm", "rule"])
def test_scorers_produce_calibrated_probabilities(guide_csv, kind):
    path, _ = guide_csv
    inc = build_incident_table(read_guide(path), heldout_frac=0.0)
    scorer = fit_scorer(inc, feature_columns(inc), kind=kind)
    scored, report = score_table(inc, scorer)
    assert scored["s"].between(0, 1).all() and scored["m"].between(0, 1).all()
    order = np.argsort(scored["s"].to_numpy())
    assert np.all(np.diff(scored["m"].to_numpy()[order]) >= -1e-12)  # isotonic theo s
    assert report["auroc_s2"] > 0.6
    # scorer suy giảm (các feature quan trọng nhất bị làm hỏng) kém hơn nhưng vẫn là xác suất
    assert {"s_degraded", "m_degraded"} <= set(scored.columns)
    assert scored["m_degraded"].between(0, 1).all()
    if kind != "rule":
        assert report["degraded_features"]
        assert report["auroc_s2_degraded"] < report["auroc_s2"]


def test_leave_one_tenant_out_phases():
    from autoclose.data.alerts import leave_one_tenant_out

    t = pd.Series(np.arange(10, dtype=float))
    org = pd.Series(["a", "b"] * 5)
    phase = leave_one_tenant_out(t, org, "b", warmup_frac=0.2)
    assert set(phase[org == "a"]) == {"S1"}
    held = phase[(org == "b").to_numpy()]
    assert held[0] == "S2" and set(held[1:]) == {"S3"}
    with pytest.raises(ValueError, match="không tìm thấy"):
        leave_one_tenant_out(t, org, "c")


def test_alert_loading_labeling_and_table(tmp_path):
    recs = [
        {
            "timestamp": f"2023-01-0{1 + i // 5}T0{i % 5}:00:00Z",
            "rule": {"id": 500 + i % 3, "level": 3 + i % 2, "groups": ["ids", "web"]},
            "agent": {"name": "host1" if i % 2 else "host2"},
        }
        for i in range(30)
    ]
    path = tmp_path / "wazuh.json"
    path.write_text("\n".join(json.dumps(r) for r in recs))
    fields = {
        "time": "timestamp",
        "rule_id": "rule.id",
        "rule_level": "rule.level",
        "rule_groups": "rule.groups",
        "host": "agent.name",
    }
    alerts = load_jsonl([path], fields, source="wazuh")
    assert get_path(recs[0], "rule.groups") == "ids;web"
    windows = pd.DataFrame({"start": ["2023-01-02T00:00:00Z"], "end": ["2023-01-02T02:00:00Z"]})
    y = label_by_windows(alerts, windows)
    assert y.sum() == 3
    table = build_alert_table(alerts, y, org_col="host")
    assert {"t", "org", "phase", "y", "rule_level", "rule_volume_1h"} <= set(table.columns)
    log = pd.DataFrame({"time": ["2023-01-03T01:00:00Z"], "host": ["host1"]})
    lab_y = label_from_attack_log(alerts, log)
    assert lab_y.sum() >= 1 and lab_y[alerts["host"] == "host2"].sum() == 0
