import numpy as np
import pytest

from autoclose.calib import (
    CalibrationSet,
    fnr_empirical,
    fnr_hajek,
    linear_terms,
    proxy_dr,
    proxy_ht,
    proxy_range,
    term_range,
)
from autoclose.calib.estimators import to_unit_interval


def test_ht_equals_full_labels_when_everything_is_observed(rng):
    s = rng.random(1000)
    y = (rng.random(1000) < 0.3).astype(float)
    u = proxy_ht(y, np.ones(1000, bool), np.ones(1000))
    np.testing.assert_allclose(u, y)
    np.testing.assert_allclose(linear_terms(u, s, 0.4, "fnr", 0.05), y * ((s <= 0.4) - 0.05))


@pytest.mark.parametrize("estimator", ["ht", "dr"])
def test_proxies_are_unbiased_given_covariates_and_labels(rng, estimator):
    """M1: lấy trung bình qua audit lottery khôi phục chính xác E[Y (1{s<=tau} - beta)]."""
    n, q, tau, beta = 4000, 0.05, 0.5, 0.05
    s = rng.random(n)
    y = (rng.random(n) < 0.3).astype(float)
    m = np.full(n, 0.9)  # cố ý dùng mô hình sai: DR vẫn phải không chệch
    closed = s <= 0.6
    p = np.where(closed, q, 1.0)
    target = np.mean(y * ((s <= tau) - beta))
    means = []
    for _ in range(2000):
        observed = ~closed | (rng.random(n) < q)
        if estimator == "ht":
            u = proxy_ht(y, observed, p)
        else:
            u = proxy_dr(y, observed, p, m)
        means.append(np.mean(linear_terms(u, s, tau, "fnr", beta)))
    means = np.array(means)
    se = means.std(ddof=1) / np.sqrt(means.size)
    assert abs(means.mean() - target) < 4 * se


@pytest.mark.parametrize("estimator", ["ht", "dr"])
@pytest.mark.parametrize("risk,level", [("fnr", 0.05), ("fnr", 0.2), ("for", 0.01)])
def test_terms_stay_inside_their_declared_range(rng, estimator, risk, level):
    n, floor = 5000, 0.02
    s = rng.random(n)
    y = (rng.random(n) < 0.4).astype(float)
    p = np.where(rng.random(n) < 0.5, 1.0, rng.uniform(floor, 1.0, n))
    observed = rng.random(n) < p
    m = rng.random(n)
    u = proxy_ht(y, observed, p) if estimator == "ht" else proxy_dr(y, observed, p, m)
    u_lo, u_hi = proxy_range(estimator, floor)
    assert u.min() >= u_lo - 1e-9 and u.max() <= u_hi + 1e-9
    lo, hi = term_range(u_lo, u_hi, risk, level)
    for tau in (0.0, 0.3, 0.7, 1.0):
        z = linear_terms(u, s, tau, risk, level)
        assert z.min() >= lo - 1e-9 and z.max() <= hi + 1e-9
        w, c = to_unit_interval(z, lo, hi)
        assert 0 <= c <= 1
        # mean(w) - c cùng dấu với mean(z): ràng buộc được giữ nguyên
        np.testing.assert_allclose(w.mean() - c, z.mean() / (hi - lo), atol=1e-12)


def test_ht_unit_threshold_equals_beta():
    lo, hi = term_range(*proxy_range("ht", 0.01), "fnr", 0.05)
    assert lo == pytest.approx(-5.0) and hi == pytest.approx(95.0)
    _, c = to_unit_interval(np.zeros(1), lo, hi)
    assert c == pytest.approx(0.05)


def test_hajek_matches_empirical_fnr_with_full_labels(rng):
    s = rng.random(3000)
    y = (rng.random(3000) < 0.3).astype(float)
    taus = np.linspace(0, 1, 11)
    u = proxy_ht(y, np.ones(3000, bool), np.ones(3000))
    np.testing.assert_allclose(fnr_hajek(s, u, taus), fnr_empirical(s, y, taus))


def test_fnr_empirical_counts_ties_as_closed():
    s = np.array([0.1, 0.2, 0.2, 0.9])
    y = np.array([1, 1, 0, 1])
    np.testing.assert_allclose(fnr_empirical(s, y, [0.05, 0.1, 0.2, 1.0]), [0, 1 / 3, 2 / 3, 1])


def test_calibration_set_refuses_visible_hidden_labels():
    with pytest.raises(ValueError, match="chưa được quan sát"):
        CalibrationSet(s=[0.1, 0.9], y=[1.0, 0.0], observed=[False, True], p=[0.05, 1.0])
    with pytest.raises(ValueError, match="không có label"):
        CalibrationSet(s=[0.1], y=[np.nan], observed=[True], p=[1.0])
    with pytest.raises(ValueError, match="propensities"):
        CalibrationSet(s=[0.1], y=[np.nan], observed=[False], p=[1.5])
    with pytest.raises(ValueError, match="propensity 0"):
        CalibrationSet(s=[0.1], y=[1.0], observed=[True], p=[0.0])
    # incident bị đóng không bao giờ có thể được audit (không có audit budget) vẫn được chấp nhận
    assert CalibrationSet(s=[0.1], y=[np.nan], observed=[False], p=[0.0]).n == 1
