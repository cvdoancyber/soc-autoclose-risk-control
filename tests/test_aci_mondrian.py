import numpy as np
import pytest

from autoclose.calib import (
    ACITarget,
    CalibrationSet,
    GroupThreshold,
    density_ratio_weights,
    mondrian_thresholds,
    rcps_threshold,
    thresholds_per_incident,
)

from .conftest import draw_incidents


def test_aci_only_tightens_and_respects_the_floor():
    aci = ACITarget(beta=0.05, gamma=0.5, beta_min=0.01)
    assert aci.update(0.20) == pytest.approx(0.01)  # trượt lớn: kẹp tại floor
    assert aci.update(0.0) == pytest.approx(0.035)  # phục hồi dần về beta ...
    assert aci.update(0.0) == pytest.approx(0.05)  # ... nhưng không bao giờ vượt quá
    assert aci.update(np.nan) == pytest.approx(0.05)
    with pytest.raises(ValueError):
        ACITarget(beta=0.05, beta_min=0.1)


def test_group_threshold_maps_incidents():
    gt = GroupThreshold(by_group={0: 0.2, 1: 0.5}, default=0.1)
    np.testing.assert_allclose(gt.per_incident(np.array([0, 1, 7])), [0.2, 0.5, 0.1])
    np.testing.assert_allclose(thresholds_per_incident(0.3, None, 2), [0.3, 0.3])


def _cs_two_groups(rng, n_small):
    s1, y1 = draw_incidents(rng, 20000)
    s2, y2 = draw_incidents(rng, n_small)
    s, y = np.r_[s1, s2], np.r_[y1, y2]
    group = np.r_[np.zeros(s1.size, int), np.ones(s2.size, int)]
    return CalibrationSet(s=s, y=y, observed=np.ones_like(y, bool), p=np.ones_like(y), group=group)


def test_mondrian_small_group_falls_back_to_the_pooled_threshold(rng):
    cs = _cs_two_groups(rng, n_small=40)

    def select(sub, delta, weights=None, w_max=None):
        return rcps_threshold(sub, level=0.05, delta=delta, pi_floor=1.0, weights=weights, w_max=w_max)

    gt = mondrian_thresholds(cs, select, delta=0.1, n_min=30)
    pooled = select(cs, 0.1)
    assert gt.by_group[1] <= pooled
    assert gt.default == min(pooled, *gt.by_group.values())


def test_density_ratio_weights_are_near_one_without_shift(rng):
    x = rng.normal(size=(4000, 2))
    w = density_ratio_weights(x, rng.normal(size=(4000, 2)))
    assert abs(np.median(w) - 1.0) < 0.15


def test_density_ratio_weights_follow_the_shift(rng):
    src = rng.normal(0.0, 1.0, size=(5000, 1))
    tgt = rng.normal(1.0, 1.0, size=(5000, 1))
    w = density_ratio_weights(src, tgt, w_max=50)
    assert np.corrcoef(src[:, 0], w)[0, 1] > 0.5
