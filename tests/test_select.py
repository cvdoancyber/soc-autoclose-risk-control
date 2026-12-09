import numpy as np
import pytest

from autoclose.calib import (
    NO_AUTOCLOSE,
    CalibrationSet,
    conformal_threshold,
    fixed_sequence,
    fnr_empirical,
    naive_threshold,
    oracle_threshold,
    rcps_threshold,
)

from .conftest import draw_incidents, selective_labels, true_fnr

BETA, DELTA, Q = 0.05, 0.10, 0.05


def test_fixed_sequence_stops_at_the_first_failure():
    tau, n_safe = fixed_sequence(np.array([0.3, 0.1, 0.2, 0.4]), lambda t: t != 0.3)
    assert tau == 0.2 and n_safe == 2
    assert fixed_sequence(np.array([0.1]), lambda t: False) == (NO_AUTOCLOSE, 0)


def test_oracle_threshold_is_the_largest_feasible_one(rng):
    s, y = draw_incidents(rng, 5000)
    tau = oracle_threshold(s, y, BETA)
    assert fnr_empirical(s, y, [tau])[0] <= BETA
    next_pos = np.sort(s[y == 1])[np.searchsorted(np.sort(s[y == 1]), tau, side="right")]
    assert fnr_empirical(s, y, [next_pos])[0] > BETA
    assert oracle_threshold(s, np.zeros_like(y), BETA) == np.inf


def _deployed_threshold(rng):
    s, y = draw_incidents(rng, 20000)
    return oracle_threshold(s, y, BETA)


def _violation_rate(rng, method, reps, n):
    tau0 = _deployed_threshold(rng)
    viol = []
    for _ in range(reps):
        s, y = draw_incidents(rng, n)
        cs = selective_labels(rng, s, y, tau0, Q)
        tau = method(cs)
        viol.append(true_fnr(tau) > BETA if np.isfinite(tau) else tau == np.inf)
    return float(np.mean(viol))


def _p1(cs):
    return rcps_threshold(cs, level=BETA, delta=DELTA, pi_floor=Q, grid_size=100)


def test_rcps_controls_the_risk_quick(rng):
    rate = _violation_rate(rng, _p1, reps=80, n=8000)
    assert rate <= DELTA + 3 * np.sqrt(DELTA * (1 - DELTA) / 80)


@pytest.mark.slow
def test_rcps_controls_the_risk(rng):
    rate = _violation_rate(rng, _p1, reps=400, n=20000)
    assert rate <= DELTA + 3 * np.sqrt(DELTA * (1 - DELTA) / 400)


def test_naive_recalibration_violates_under_selective_labels(rng):
    """H1 mechanism: missed true incidents vanish from the labeled sample."""
    rate = _violation_rate(rng, lambda cs: naive_threshold(cs, BETA, 100), reps=40, n=8000)
    assert rate > 0.5


def test_conformal_on_observed_labels_violates(rng):
    rate = _violation_rate(rng, lambda cs: conformal_threshold(cs, BETA), reps=40, n=8000)
    assert rate > 0.5


def test_conformal_with_full_labels_is_close_to_valid(rng):
    hits = []
    for _ in range(300):
        s, y = draw_incidents(rng, 2000)
        cs = CalibrationSet(s=s, y=y, observed=np.ones_like(y, bool), p=np.ones_like(y))
        hits.append(true_fnr(conformal_threshold(cs, BETA)))
    # marginal guarantee: the expected miss rate is at most beta
    assert np.mean(hits) <= BETA + 0.005


def test_rcps_closes_nothing_without_enough_evidence(rng):
    s, y = draw_incidents(rng, 300)
    cs = selective_labels(rng, s, y, 0.5, 0.01)
    assert rcps_threshold(cs, level=0.001, delta=DELTA, pi_floor=0.01) == NO_AUTOCLOSE


def test_rcps_refuses_propensities_below_the_floor(rng):
    s, y = draw_incidents(rng, 500)
    cs = selective_labels(rng, s, y, 0.5, 0.01)
    with pytest.raises(ValueError, match="pi_floor"):
        rcps_threshold(cs, level=BETA, delta=DELTA, pi_floor=0.05)


@pytest.mark.parametrize("bound", ["hoeffding", "eb", "betting"])
@pytest.mark.parametrize("estimator", ["ht", "dr"])
def test_all_variants_run_and_are_conservative_on_one_draw(rng, bound, estimator):
    s, y = draw_incidents(rng, 20000)
    cs = selective_labels(rng, s, y, oracle_threshold(s, y, BETA), Q)
    tau = rcps_threshold(cs, level=BETA, delta=DELTA, pi_floor=Q, bound=bound, estimator=estimator)
    assert tau == NO_AUTOCLOSE or true_fnr(tau) <= BETA + 0.02


def test_false_omission_rate_variant(rng):
    s, y = draw_incidents(rng, 20000)
    cs = selective_labels(rng, s, y, 0.5, 0.1)
    tau = rcps_threshold(cs, level=0.05, delta=DELTA, pi_floor=0.1, risk="for")
    if np.isfinite(tau):
        closed = s <= tau
        assert y[closed].mean() <= 0.08


def test_per_unit_floors_equal_the_constant_floor_when_they_coincide(rng):
    s, y = draw_incidents(rng, 8000)
    cs = selective_labels(rng, s, y, _deployed_threshold(rng), Q)
    a = rcps_threshold(cs, level=BETA, delta=DELTA, pi_floor=Q)
    b = rcps_threshold(cs, level=BETA, delta=DELTA, pi_floor=np.full(cs.n, Q))
    assert a == b


def test_per_unit_floors_use_full_strength_evidence_and_stay_valid(rng):
    """Half the units come from a fully observed window (floor 1): more automation, still valid."""
    tau_dep = _deployed_threshold(rng)
    hits, autos_mixed, autos_global = 0, [], []
    reps = 150
    for _ in range(reps):
        s, y = draw_incidents(rng, 6000)
        cs = selective_labels(rng, s, y, tau_dep, Q)
        full = np.arange(cs.n) < cs.n // 2  # first window: nothing was closed, every label observed
        observed = cs.observed | full
        cs = CalibrationSet(
            s=cs.s,
            y=np.where(observed, y, np.nan),
            observed=observed,
            p=np.where(full, 1.0, cs.p),
            floor=np.where(full, 1.0, Q),
        )
        tau = rcps_threshold(cs, level=BETA, delta=DELTA)  # uses cs.floor
        hits += true_fnr(tau) > BETA if np.isfinite(tau) else 0
        autos_mixed.append(np.mean(s <= tau))
        autos_global.append(np.mean(s <= rcps_threshold(cs, level=BETA, delta=DELTA, pi_floor=Q)))
    assert hits / reps <= DELTA + 0.05
    assert np.mean(autos_mixed) > np.mean(autos_global)


def test_zero_floor_means_nothing_can_be_certified(rng):
    s, y = draw_incidents(rng, 2000)
    cs = selective_labels(rng, s, y, _deployed_threshold(rng), Q)
    floors = np.full(cs.n, Q)
    floors[0] = 0.0
    assert rcps_threshold(cs, level=BETA, delta=DELTA, pi_floor=floors) == NO_AUTOCLOSE
