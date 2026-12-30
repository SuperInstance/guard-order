"""Numerical guard-order verifier (mirrors the Lean lemma). Implement the two stubs."""

# Positive E2M1 grid values.
E2M1_GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def e2m1_grid():
    """The positive E2M1 (NVFP4) grid values, ascending."""
    return list(E2M1_GRID)


def affine_guard(x, eps):
    """The affine guard (1-eps)*x + eps."""
    return (1.0 - eps) * x + eps


def boundary_null_expectation(f):
    """E[f] for the two-point boundary null E in {0, 2}, P(E=2)=1/2 (so E[E]=1)."""
    return 0.5 * f(0.0) + 0.5 * f(2.0)


def q_down(x, s=1.0):
    """Floor quantiser: largest s*g (g in E2M1_GRID) with s*g <= x. Downward: q_down(x) <= x.

    For x >= 0 this always exists (0 is in the grid).
    """
    # Find the largest grid value s*g such that s*g <= x
    # We iterate through the grid in reverse order to find the largest valid value
    grid_values = [s * g for g in E2M1_GRID]
    for value in reversed(grid_values):
        if value <= x:
            return value
    # If no value is <= x, return the smallest (which should be 0)
    return grid_values[0]


def guard_order_pipeline(x, eps, c):
    """guard -> floor -> clamp: max(c, q_down(affine_guard(x, eps))).

    One line implementation using q_down and affine_guard.
    """
    return max(c, q_down(affine_guard(x, eps)))
