import numpy as np
import pytest

from autoclose.calib import BOUND_TESTS, betting_test, hoeffding_test

DELTA = 0.10


@pytest.mark.parametrize("name", ["hoeffding", "eb", "betting"])
@pytest.mark.parametrize("c", [0.05, 0.3])
def test_type_one_error_at_the_null_boundary(rng, name, c):
    """Dữ liệu có trung bình đúng bằng c phải được kết luận an toàn với tần suất không quá delta."""
    test = BOUND_TESTS[name]
    reps, n = 1500, 400
    rejections = sum(test((rng.random(n) < c).astype(float), c, DELTA) for _ in range(reps))
    slack = 3 * np.sqrt(DELTA * (1 - DELTA) / reps)
    assert rejections / reps <= DELTA + slack


def test_betting_has_power_when_the_mean_is_clearly_below(rng):
    hits = sum(betting_test((rng.random(2000) < 0.2).astype(float), 0.3, DELTA) for _ in range(200))
    assert hits / 200 > 0.95


def test_betting_beats_hoeffding_for_low_variance_terms(rng):
    """Số hạng selective-label hầu như luôn nằm ở c; các kiểm định thích nghi theo phương sai tận dụng điều đó."""
    n, c = 20000, 0.05
    w = np.full(n, c - 0.002)
    w[rng.choice(n, 3, replace=False)] = 1.0  # sự kiện hiếm nhưng tốn kém
    assert w.mean() < c
    assert betting_test(w, c, DELTA)
    assert not hoeffding_test(w, c, DELTA)


def test_edge_cases():
    assert not betting_test(np.array([]), 0.5, DELTA)
    assert not hoeffding_test(np.array([]), 0.5, DELTA)
    assert not BOUND_TESTS["eb"](np.array([0.1]), 0.5, DELTA)
    assert betting_test(np.array([0.2, 0.3]), 1.0, DELTA)
    assert not betting_test(np.array([0.2, 0.3]), 0.0, DELTA)


def test_betting_accepts_one_threshold_per_observation():
    rng = np.random.default_rng(5)
    w = rng.beta(2, 8, size=3000)
    c = 0.25
    assert betting_test(w, c, 0.1) == betting_test(w, np.full(w.size, c), 0.1)
    # số hạng có ngưỡng bằng 0 chỉ có thể chống lại bảo đảm
    assert not betting_test(np.zeros(10), np.zeros(10), 0.1)
