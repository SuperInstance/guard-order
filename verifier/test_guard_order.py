import math
import pytest
import guard_order as go


def test_grid():
    assert go.e2m1_grid() == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


@pytest.mark.parametrize("x", [0.0, 0.25, 0.5, 0.7, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 5.0, 6.0, 7.5, 100.0])
def test_q_down_downward(x):
    assert go.q_down(x) <= x + 1e-12


@pytest.mark.parametrize("g", [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
def test_q_down_idempotent_on_grid(g):
    assert math.isclose(go.q_down(g), g, abs_tol=1e-12)


def test_q_down_specific():
    assert math.isclose(go.q_down(1.2), 1.0)
    assert math.isclose(go.q_down(2.5), 2.0)
    assert math.isclose(go.q_down(5.0), 4.0)
    assert math.isclose(go.q_down(0.25), 0.0)


@pytest.mark.parametrize("eps", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("x", [0.0, 0.5, 1.0, 2.0, 6.0, 20.0])
def test_guard_order_valid(x, eps):
    c = eps  # clamp at eps (the largest valid clamp)
    bound = (1.0 - eps) * x + eps
    assert go.guard_order_pipeline(x, eps, c) <= bound + 1e-12


def test_bare_clamp_fails_boundary_null():
    eps = 0.5
    f = lambda x: max(eps, go.q_down(x))
    # E[f] = 0.5*eps + 0.5*2 = 1 + eps/2 > 1
    assert go.boundary_null_expectation(f) > 1.0
    assert math.isclose(go.boundary_null_expectation(f), 1.0 + eps / 2.0)


def test_guarded_pipeline_passes_boundary_null():
    eps = 0.5
    c = eps
    f = lambda x: go.guard_order_pipeline(x, eps, c)
    assert go.boundary_null_expectation(f) <= 1.0 + 1e-12
