import numpy as np
import pandas as pd
import pytest

from autoclose.calib import fixed_threshold_from_labels
from autoclose.data import SyntheticConfig, generate_synthetic
from autoclose.sim import (
    AuditDesign,
    DelayModel,
    SimSettings,
    get_method,
    neyman_allocation,
    org_bootstrap,
    simulate,
    volume_groups,
)
from autoclose.sim import runner as runner_module

SMALL = SyntheticConfig(hours=240.0, rate_per_hour=300.0, n_orgs=30)


def _stream(seed=0, cfg=SMALL):
    df, risk = generate_synthetic(cfg, seed)
    s1 = df[df["phase"] == "S1"]
    b0 = fixed_threshold_from_labels(s1["s"].to_numpy(), s1["y"].to_numpy(), 0.05)
    return df, risk, b0


def test_delay_model_truncates_at_maturity():
    dm = DelayModel()
    assert dm.l_max() == pytest.approx(8.0 * np.exp(0.5 * 2.3263478740), rel=1e-6)
    z = np.random.default_rng(0).standard_normal(10000)
    d_aud = dm.sample(z, np.ones(10000, bool))
    d_esc = dm.sample(z, np.zeros(10000, bool))
    assert d_aud.max() <= dm.l_max() and d_esc.max() <= dm.l_max()
    assert np.median(d_aud) > np.median(d_esc)


def test_neyman_allocation_meets_budget_and_floor(rng):
    v = rng.random(5000) ** 3
    pi, c = neyman_allocation(v, 0.02, 0.005)
    assert pi.mean() == pytest.approx(0.02, rel=1e-6)
    assert pi.min() >= 0.005 and pi.max() <= 1.0
    order = np.argsort(v)
    assert np.all(np.diff(pi[order]) >= -1e-12)  # more audits where a miss is likelier
    design = AuditDesign.fit_active(v, 0.02, 0.005)
    np.testing.assert_allclose(design.probabilities(v), pi, rtol=1e-6)


def test_synthetic_risk_model_matches_the_empirical_fnr():
    cfg = SyntheticConfig(hours=200.0, rate_per_hour=2000.0, drift="scorer", drift_at=0.0)
    df, risk = generate_synthetic(cfg, 3)
    bound = risk.bind(df)
    idx = np.arange(len(df))
    for tau in (0.2, 0.4, 0.6):
        emp = ((df["s"] <= tau) & (df["y"] == 1)).sum() / df["y"].sum()
        assert bound.fnr(idx, np.full(len(df), tau)) == pytest.approx(emp, abs=0.01)


def test_calibrator_only_sees_escalated_or_audited_labels(monkeypatch):
    df, risk, b0 = _stream(1)
    seen = []
    real = runner_module.rcps_threshold

    def spy(cs, **kw):
        seen.append(cs)
        return real(cs, **kw)

    monkeypatch.setattr(runner_module, "rcps_threshold", spy)
    simulate(df, get_method("p1"), SimSettings(), b0_tau=b0, risk_model=risk)
    assert seen
    for cs in seen:
        assert np.all(np.isnan(cs.y[~cs.observed]))
        closed = cs.s <= cs.deployed
        # a closed incident is observed only through an audit drawn with probability p < 1
        assert np.all(cs.p[closed] < 1) and np.all(cs.p[~closed] == 1)
        assert np.all(cs.observed[~closed])


def test_simulation_is_deterministic_for_a_given_stream():
    df, risk, b0 = _stream(2)
    a = simulate(df, get_method("p2"), SimSettings(), b0_tau=b0, risk_model=risk)
    b = simulate(df, get_method("p2"), SimSettings(), b0_tau=b0, risk_model=risk)
    pd.testing.assert_frame_equal(a, b)


def test_oracle_meets_the_target_on_hidden_labels():
    df, risk, b0 = _stream(3)
    out = simulate(df, get_method("oracle"), SimSettings(), b0_tau=b0, risk_model=risk)
    assert (out["fnr_dep"] <= 0.05 + 1e-12).all()
    assert np.allclose(out["rel_automation"], 1.0)


def test_no_audits_means_no_certified_automation():
    df, risk, b0 = _stream(4)
    out = simulate(df, get_method("p1"), SimSettings(budget=0.0), b0_tau=b0, risk_model=risk)
    assert (out["automation"] == 0).all()


@pytest.mark.parametrize("name", ["b0", "b1", "b2", "b3", "p1", "p1_for", "p2", "p2_dr", "p3", "p4"])
def test_every_method_runs(name):
    df, risk, b0 = _stream(5)
    out = simulate(df, get_method(name), SimSettings(grid_size=60), b0_tau=b0, risk_model=risk)
    assert len(out) > 0 and out["method"].eq(name).all()
    assert out["automation"].between(0, 1).all()


def _violation(name, seeds, **settings):
    rates = []
    for seed in seeds:
        df, risk, b0 = _stream(seed)
        out = simulate(df, get_method(name), SimSettings(grid_size=100, **settings), b0_tau=b0, risk_model=risk)
        rates.append(out["viol_in"].to_numpy())
    return float(np.mean(np.concatenate(rates)))


def test_naive_recalibration_violates_in_closed_loop():
    assert _violation("b1", range(3)) > 0.5


@pytest.mark.slow
def test_p1_controls_the_in_window_risk():
    rate = _violation("p1", range(40))
    assert rate <= 0.10 + 0.05


def test_volume_groups_put_new_tenants_apart():
    hist = pd.DataFrame({"org": ["a"] * 5 + ["b"] * 2 + ["c"], "phase": ["S1"] * 8})
    g = volume_groups(hist, pd.Series(["a", "b", "c", "z"]), 2)
    assert g[-1] == 2 and g[0] != g[2]


def test_org_bootstrap_keeps_each_tenant_timeline(rng):
    df = pd.DataFrame({"t": [0.0, 1.0, 2.0, 3.0], "org": ["a", "a", "b", "b"], "v": [1, 2, 3, 4]})
    out = org_bootstrap(df, rng)
    assert out["t"].is_monotonic_increasing
    for _, part in out.groupby("org"):
        assert part["v"].tolist() in ([1, 2], [3, 4])


def test_gradual_drift_builds_up_over_the_ramp():
    from autoclose.data.synthetic import SyntheticConfig, generate_synthetic

    cfg = SyntheticConfig(hours=200, rate_per_hour=200, drift="prevalence", drift_at=0.5, drift_ramp_hours=40)
    df, _ = generate_synthetic(cfg, seed=3)
    before = df[df["t"] < 100]["pi1"].mean()
    middle = df[(df["t"] >= 118) & (df["t"] < 122)]["pi1"].mean()
    after = df[df["t"] >= 140]["pi1"].mean()
    assert before < middle < after
    abrupt, _ = generate_synthetic(SyntheticConfig(hours=200, rate_per_hour=200, drift="prevalence", drift_at=0.5), 3)
    assert abrupt[abrupt["t"] >= 100]["pi1"].mean() == pytest.approx(after, rel=0.05)


def test_floors_are_recorded_and_warm_up_evidence_counts():
    """Warm-up incidents carry the warm-up floor; a window that closes nothing has floor 1."""
    from autoclose.sim.audit import AuditDesign

    assert AuditDesign.uniform(0.05).floor() == 0.05
    active = AuditDesign(kind="active", c=0.3, pi_min=0.01)
    assert active.floor() == 0.01
    assert AuditDesign(kind="active", c=np.inf, pi_min=0.01).floor() == 1.0
