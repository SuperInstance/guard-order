"""Tests for the validity phase-diagram core against the exact harness."""
import sys
import numpy as np
from fractions import Fraction

sys.path.insert(0, "/home/caseydigennaro/fleet-handoff/data/validity-phase")
sys.path.insert(0, "/home/caseydigennaro/fleet-handoff/data/nvfp4-transport")
import validity_phase as vp
import nvfp4_transport as nt


def test_guard_down_matches_harness():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 20, 5000)
    for eps in (0.05, 0.25, 0.5, 0.123):
        gv = vp.guard_down(x, eps)
        ex = np.array([nt.affine_guard_down(float(v), eps) for v in x])
        assert np.array_equal(gv, ex)


def test_guard_down_never_exceeds_exact():
    rng = np.random.default_rng(7)
    x = rng.uniform(0, 30, 2000)
    for eps in (0.05, 0.25, 0.3, 0.5):
        gv = vp.guard_down(x, eps)
        for xi, gi in zip(x, gv):
            assert Fraction(gi) <= vp.exact_guard(float(xi), eps)


def test_block_quantiser_matches_harness():
    rng = np.random.default_rng(3)
    E = rng.exponential(1.0, 4096)
    for eps in (0.05, 0.25, 0.5):
        for c in (0.0, eps, 0.5 * eps):
            res = nt.transport(list(E), eps=eps, c=c)
            Hq = vp.pipeline_quantised(E, eps, c)
            assert np.abs(Hq - np.array(res.transported)).max() == 0.0


def test_quantise_single_matches_block_and_exact():
    rng = np.random.default_rng(2)
    x = np.concatenate([rng.uniform(0.01, 20, 300), [2.0, 3.0, 4.0, 6.0, 1.75, 2.75]])
    for eps in (0.05, 0.25, 0.5):
        g = vp.guard_down(x, eps)
        qs = vp.quantise_single(g)
        qb = np.array([vp.quantise_block(np.full(16, gi), c=0.0)[0][0] for gi in g])
        ex = np.array([float(vp.exact_block_floor(float(xi), eps)[0]) for xi in x])
        assert np.abs(qs - qb).max() == 0.0
        assert np.abs(qs - ex).max() == 0.0


def test_exact_two_point_values():
    # harness transcript: x=2, eps=0.25, c=0.25 -> E[H_q] = 31/32; unq = 1
    assert vp.exact_null_mean_quantised(2.0, 0.25, 0.25) == Fraction(31, 32)
    assert vp.exact_null_mean_unquantised(2.0, 0.25, 0.25) == Fraction(1)
    # quantized null-specific boundary for {0,2}, eps=0.25 is exactly 0.3125
    assert Fraction(vp.exact_block_floor(2.0, 0.25)[0]) == Fraction(27, 16)
    assert (Fraction(2) - Fraction(27, 16)) / 1 == Fraction(5, 16)
    assert vp.exact_null_mean_quantised(2.0, 0.25, 0.3125) == Fraction(1)
    # unquantized boundary at c=eps is tight (mean 1) for every x
    for x in (1.5, 2.0, 3.0, 6.0):
        assert vp.exact_null_mean_unquantised(x, 0.25, 0.25) == Fraction(1)


def test_worst_case_boundary_is_c_eq_eps():
    import run_phase as rp
    for eps in (0.05, 0.25, 0.5):
        xg = rp.build_x_grid(eps)
        # c = eps  -> sup = 1 (valid)
        su, _, _ = vp.sup_over_nulls(lambda z: vp.pipeline_unquantised(z, eps, eps), xg)
        sq, _, _ = vp.sup_over_nulls(lambda z: vp.pipeline_quantised_single(z, eps, eps), xg)
        assert abs(su - 1.0) < 1e-9 and abs(sq - 1.0) < 1e-6
        # c = 1.01 eps -> sup matches 1+(c-eps) (invalid) for both
        c = 1.01 * eps
        su, _, _ = vp.sup_over_nulls(lambda z: vp.pipeline_unquantised(z, eps, c), xg)
        sq, _, _ = vp.sup_over_nulls(lambda z: vp.pipeline_quantised_single(z, eps, c), xg)
        assert su > 1.0 and sq > 1.0
        assert abs(su - (1.0 + (c - eps))) < 1e-6
        assert abs(sq - (1.0 + (c - eps))) < 1e-5


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("all tests passed")
