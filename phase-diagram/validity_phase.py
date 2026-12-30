"""The validity phase-diagram core: the guard-order e-value pipeline, vectorised.

Construction (mirrors guard-order/lean/GuardOrderExpectation.lean and the
nvfp4-transport harness):

    E  : a non-negative e-value with E[E] <= 1   (the null)
    g  = affine_guard_down(E, eps) = largest binary64 <= (1-eps)*E + eps
    Q  = q_down_s : floor onto the grid s * {0, 1/2, 1, 3/2, 2, 3, 4, 6}
    H  = max(c, Q(g))                                (the guarded e-value)

The Lean lemma proves  E[H] <= 1  whenever  c <= eps  and  Q y <= y  and
G x <= (1-eps)x + eps.  This module implements both

  * the UNQUANTISED pipeline   H_u = max(c, g)        (identity quantiser), and
  * the NVFP4-QUANTISED pipeline  H_q = max(c, block_quantiser(g))

with the exact E2M1 floor and E4M3 per-16-block scale of the transport
harness (nvfp4_transport.py), and provides the exact population supremum
over nulls (a one-constraint LP whose extreme points are two-point nulls
{0, x} with P(E=x)=1/x).

All array arithmetic is float64; the guard uses longdouble (113-bit) so the
downward rounding matches the exact rational guard of the harness to within
one ulp (checked against fractions.Fraction in test_validity_phase.py).
"""

from __future__ import annotations

import math
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, "/home/caseydigennaro/fleet-handoff/data/nvfp4-transport")
import nvfp4_transport as nt  # noqa: E402  (single source of truth for the codec)

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
BLOCK_SIZE = 16
E4M3_MAX = 448.0

# Sorted finite non-negative E4M3 values (byte 0..0x7E) from the harness table.
_E4M3_VALUES = np.array([float(v) for v, _b in nt._E4M3_TABLE], dtype=np.float64)
_E4M3_BYTES = np.array([b for _v, b in nt._E4M3_TABLE], dtype=np.int64)
_E4M3_MIN_POS = float(Fraction(1, 512))


# ---------------------------------------------------------------------------
# Guard (downward rounded), vectorised.
# ---------------------------------------------------------------------------


def guard_down(E, eps):
    """Largest binary64 <= (1-eps)*E + eps, i.e. the harness's affine_guard_down.

    Computed in longdouble (113-bit mantissa) then rounded down to float64, so
    the result is <= the exact rational guard for every input (a 113-bit
    approximation cannot cross a 53-bit rounding boundary except at a measure-
    zero set; the exact check is in test_validity_phase.py).
    """
    El = np.asarray(E, dtype=np.longdouble)
    epl = np.longdouble(eps)
    h = (np.longdouble(1) - epl) * El + epl
    g = h.astype(np.float64)
    over = g.astype(np.longdouble) > h
    return np.where(over, np.nextafter(g, -np.inf), g)


# ---------------------------------------------------------------------------
# E2M1 floor, vectorised.
# ---------------------------------------------------------------------------


def _floor_grid_row(y, grid):
    """Floor y (nb, k) onto grid (nb, 8): largest grid value <= y per element."""
    le = grid[:, :, None] <= y[:, None, :]
    idx = np.maximum(le.sum(axis=1) - 1, 0)
    rows = np.arange(y.shape[0])[:, None]
    return grid[rows, idx]


def global_exponent(amax):
    """Smallest integer e with amax <= 448*6*2^e (matches _global_exponent)."""
    if amax <= 0:
        return 0
    ratio = np.longdouble(amax) / np.longdouble(E4M3_MAX * 6.0)
    e = int(math.floor(math.log2(float(ratio)))) if ratio > 0 else 0
    while np.longdouble(E4M3_MAX * 6.0) * (np.longdouble(2) ** e) < np.longdouble(amax):
        e += 1
    while e > -400 and np.longdouble(E4M3_MAX * 6.0) * (np.longdouble(2) ** (e - 1)) >= np.longdouble(amax):
        e -= 1
    return e


def quantise_block(g, eps=None, c=None, block_size=BLOCK_SIZE):
    """The NVFP4 block quantiser of the transport harness, vectorised.

    ``g`` is the already-guarded float64 array (length N).  Returns the
    transported values H = max(c, floor_{s_block*2^e}(g)) with the per-tensor
    power-of-two global scale and the E4M3 per-block floor scale, exactly as
    nvfp4_transport.transport does.
    """
    g = np.asarray(g, dtype=np.float64)
    N = g.shape[0]
    if N == 0:
        return np.zeros(0), {}
    pad = (-N) % block_size
    gp = np.concatenate([g, np.zeros(pad)]) if pad else g
    nb = gp.shape[0] // block_size
    blocks = gp.reshape(nb, block_size)

    amax_all = float(gp.max())
    e = global_exponent(amax_all)
    two_exp = float(np.longdouble(2) ** e)

    block_amax = blocks.max(axis=1)
    target = block_amax / (6.0 * two_exp)
    idx = np.searchsorted(_E4M3_VALUES, target, side="right") - 1
    idx = np.maximum(idx, 0)
    s_bytes = _E4M3_BYTES[idx].copy()
    s_vals = _E4M3_VALUES[idx].copy()
    # anti-degeneracy: non-zero block with target < 1/512 -> smallest positive
    degen = (block_amax > 0.0) & (s_vals <= 0.0)
    s_bytes[degen] = 0x01
    s_vals[degen] = _E4M3_MIN_POS
    scale = s_vals * two_exp

    grid = scale[:, None] * E2M1[None, :]
    floored = _floor_grid_row(blocks, grid)
    out = floored.reshape(-1)[:N]
    if c is not None:
        out = np.maximum(c, out)
    return out, {"s_global_exp": e, "two_exp": two_exp, "block_scale_bytes": s_bytes}


def quantise_single(g):
    """Per-value NVFP4 floor: block scale from the value itself (pure blocks).

    For a two-point null {0, x} the block containing an x is (s_block)-scaled by
    guard(x) and floors to this value; a block of all x's is the worst case for
    the null.  Vectorised over an array of guarded values ``g``.
    """
    g = np.asarray(g, dtype=np.float64)
    out = np.zeros_like(g)
    pos = g > 0.0
    if not pos.any():
        return out
    gp = g[pos]
    with np.errstate(divide="ignore"):
        e = np.floor(np.log2(gp / (E4M3_MAX * 6.0))).astype(np.int64)
    for _ in range(8):
        too_small = np.longdouble(E4M3_MAX * 6.0) * (np.longdouble(2.0) ** e) < gp.astype(np.longdouble)
        if not too_small.any():
            break
        e[too_small] += 1
    for _ in range(8):
        too_big = (e > -400) & (np.longdouble(E4M3_MAX * 6.0) * (np.longdouble(2.0) ** (e - 1)) >= gp.astype(np.longdouble))
        if not too_big.any():
            break
        e[too_big] -= 1
    two_exp = np.ldexp(np.ones_like(gp), e)
    target = gp / (6.0 * two_exp)
    idx = np.searchsorted(_E4M3_VALUES, target, side="right") - 1
    idx = np.maximum(idx, 0)
    s_vals = _E4M3_VALUES[idx].copy()
    degen = s_vals <= 0.0
    s_vals[degen] = _E4M3_MIN_POS
    scale = s_vals * two_exp
    grid = scale[:, None] * E2M1[None, :]
    le = grid <= gp[:, None]
    j = np.maximum(le.sum(axis=1) - 1, 0)
    out[pos] = grid[np.arange(gp.shape[0]), j]
    return out


def exact_guard(x, eps):
    """Exact rational guard (1-eps)*x + eps."""
    return (Fraction(1) - Fraction(eps)) * Fraction(x) + Fraction(eps)


def exact_block_floor(x, eps):
    """Exact quantised value H of a pure block of x's under the harness codec.

    Mirrors nvfp4_transport: guard_down(x), global exponent from the guarded
    amax, E4M3 floor block scale, E2M1 floor.  Returns a Fraction.
    """
    g = nt.affine_guard_down(float(x), float(eps))
    e = nt._global_exponent(Fraction(g))
    two_exp = Fraction(2) ** e
    target = Fraction(g) / (6 * two_exp)
    sb = nt.e4m3_floor(target)
    if sb == 0:
        sb = nt.E4M3_MIN_POSITIVE_BYTE
    scale = nt.e4m3_value(sb) * two_exp
    _code, val = nt.floor_to_grid(g, scale)
    return val, Fraction(g) - val


def exact_null_mean_unquantised(x, eps, c):
    """E[H_u] of the two-point null {0,x}, P(E=x)=1/x  (x >= 1), exact."""
    H0 = max(Fraction(c), exact_guard(0.0, eps))
    Hx = max(Fraction(c), exact_guard(x, eps))
    return (1 - Fraction(1) / Fraction(x)) * H0 + (Fraction(1) / Fraction(x)) * Hx


def exact_null_mean_quantised(x, eps, c):
    """E[H_q] of the two-point null {0,x}, P(E=x)=1/x  (x >= 1), exact."""
    H0 = max(Fraction(c), exact_guard(0.0, eps))
    Hx = max(Fraction(c), exact_block_floor(x, eps)[0])
    return (1 - Fraction(1) / Fraction(x)) * H0 + (Fraction(1) / Fraction(x)) * Hx



def pipeline_unquantised(E, eps, c):
    """H_u = max(c, guard_down(E, eps))  (identity quantiser)."""
    g = guard_down(E, eps)
    return np.maximum(c, g)



def pipeline_quantised_single(E, eps, c):
    """Worst-case (pure-block) NVFP4 floor: q_down on the per-value scale."""
    g = guard_down(E, eps)
    return np.maximum(c, quantise_single(g))


def pipeline_quantised(E, eps, c):
    """H_q = max(c, NVFP4_block_floor(guard_down(E, eps)))."""
    g = guard_down(E, eps)
    return quantise_block(g, c=c)[0]


# ---------------------------------------------------------------------------
# Exact population supremum over nulls: sup_{E[E] <= 1} E[H].
# ---------------------------------------------------------------------------


def sup_over_nulls(H_fn, x_grid):
    """sup E[H] over nulls with E[E] <= 1, for a non-decreasing H.

    The LP max sum p_i H(x_i) s.t. sum p_i = 1, sum p_i x_i <= 1 has extreme
    points supported on at most two points; H non-decreasing puts the mass at
    0 and one x >= 1, giving  E[H] = (1 - 1/x) H(0) + (1/x) H(x)  for x >= 1.
    Returns (sup, argmax_x, H0).
    """
    x_grid = np.asarray(x_grid, dtype=np.float64)
    xs = x_grid[x_grid >= 1.0]
    Hx = H_fn(xs)
    H0 = float(H_fn(np.array([0.0]))[0])
    vals = (1.0 - 1.0 / xs) * H0 + (1.0 / xs) * Hx
    k = int(np.argmax(vals))
    return float(vals[k]), float(xs[k]), H0
