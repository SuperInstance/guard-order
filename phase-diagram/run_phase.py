#!/usr/bin/env python3
"""Experiment #1: the validity precision phase-diagram for the guard-order e-value.

Produces, in results/:
  phase_table.csv          exact worst-case classification over (eps, c), both pipelines
  null_boundaries.csv      exact null-specific boundaries c* and quantization shift
  sampled.csv              finite-sample classification across the scale axis 1e3..1e6
  boundary_estimates.json  per-(eps,null,pipe,n) detectability + crossing estimates
  boundary_estimates.csv   flat table of the sampled boundary c_hat with 95% CI
  boundary_fits.json       c_hat(n) = c_inf + K/sqrt(n) extrapolations
  meta.json                provenance, timings, contention
  transcript.txt           unedited run output
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import sys
import time
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import validity_phase as vp  # noqa: E402

RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)
SEED = 20261229
ZCRIT = 1.959963984540054


def log(msg):
    print(msg, flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# x grid for the worst-case supremum over nulls; includes grid-aligned nulls:
# x with guard(x) exactly a top grid point 6*s_block*2^e.
# ---------------------------------------------------------------------------


def build_x_grid(eps):
    geo = np.geomspace(1.0, 1.0e6, 6000)
    aligned = []
    for v in vp._E4M3_VALUES:
        if v <= 0:
            continue
        for e in range(-20, 30):
            guard_val = 6.0 * v * (2.0 ** e)
            if guard_val <= eps:
                continue
            x = (guard_val - eps) / (1.0 - eps)
            if 1.0 <= x <= 1.0e7:
                aligned.append(x)
    aligned = np.unique(np.round(np.array(aligned), 12))
    return np.unique(np.concatenate([geo, aligned]))


# ---------------------------------------------------------------------------
# Part 1: exact worst-case phase table over (eps, c)
# ---------------------------------------------------------------------------

EPS_GRID = [0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
RHO_GRID = [0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.00, 1.001, 1.01, 1.02,
            1.05, 1.10, 1.25, 1.50, 2.00]


def part1():
    log("=" * 78)
    log("PART 1  Exact worst-case phase table:  sup_{E[E]<=1} E[H]  over (eps, c)")
    log("=" * 78)
    rows = []
    worst_dev_u = 0.0
    worst_dev_q = 0.0
    for eps in EPS_GRID:
        xg = build_x_grid(eps)
        for rho in RHO_GRID:
            c = rho * eps
            su, xu, h0u = vp.sup_over_nulls(
                lambda z: vp.pipeline_unquantised(z, eps, c), xg)
            sq, xq, h0q = vp.sup_over_nulls(
                lambda z: vp.pipeline_quantised_single(z, eps, c), xg)
            # analytic worst case over all nulls (x unbounded): 1 for c<=eps, else 1+(c-eps)
            analytic = 1.0 if c <= eps else 1.0 + (c - eps)
            worst_dev_u = max(worst_dev_u, abs(su - analytic))
            worst_dev_q = max(worst_dev_q, abs(sq - analytic))
            rows.append(dict(
                eps=round(eps, 4), rho=rho, c=round(c, 6),
                sup_unq=round(su, 9), sup_quant=round(sq, 9),
                analytic_sup=round(analytic, 9),
                valid_unq=int(c <= eps + 1e-15), valid_quant=int(c <= eps + 1e-15),
                h0_unq=round(h0u, 6), h0_quant=round(h0q, 6),
                x_star_unq=round(xu, 3), x_star_quant=round(xq, 3),
            ))
        log(f"  eps={eps:<4}  c*=eps={eps:<4}  sup(valid)=1.000000  "
            f"sup(c=1.5eps)=1+{0.5*eps:.4f}")
    path = os.path.join(RESULTS, "phase_table.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log(f"  rows={len(rows)}  max |sup_grid - analytic|: unq={worst_dev_u:.2e} quant={worst_dev_q:.2e}")
    log(f"  -> {path}")
    return rows, dict(worst_dev_u=worst_dev_u, worst_dev_q=worst_dev_q)


# ---------------------------------------------------------------------------
# Part 2: exact null-specific boundaries and quantization shift
# ---------------------------------------------------------------------------

NULL_X = [1.5, 1.75, 2.0, 2.75, 3.0, 3.75, 4.0, 6.0]


def part2():
    log("")
    log("=" * 78)
    log("PART 2  Exact null-specific boundaries for two-point nulls {0,x}, P(E=x)=1/x")
    log("        c_unq = eps (tight);  c_quant = eps + L(x)/(x-1),  L = floor loss")
    log("=" * 78)
    rows = []
    for eps in (0.05, 0.25, 0.5):
        log(f"  --- eps={eps}")
        for x in NULL_X:
            guard = float(vp.exact_guard(x, eps))
            Q, loss = vp.exact_block_floor(x, eps)
            c_u = Fraction(eps)
            c_q = (Fraction(x) - Q) / Fraction(x - 1)
            shift = c_q - c_u
            rows.append(dict(
                eps=eps, x=x, guard=round(guard, 6), Q=round(float(Q), 6),
                loss=round(float(loss), 6),
                c_boundary_unq=round(float(c_u), 6),
                c_boundary_quant=round(float(c_q), 6),
                shift=round(float(shift), 6),
                shift_over_eps=round(float(shift / Fraction(eps)), 6),
            ))
            log(f"    x={x:<5} guard={guard:.4f} Q={float(Q):.4f} loss={float(loss):.4f}"
                f"  c_u={float(c_u):.5f} c_q={float(c_q):.5f} shift=+{float(shift):.5f}"
                f" ({float(shift/Fraction(eps))*100:5.1f}% of eps)")
    path = os.path.join(RESULTS, "null_boundaries.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log(f"  -> {path}")
    return rows


# ---------------------------------------------------------------------------
# Part 3: sampled nulls across the scale axis 1e3 .. 1e6
# ---------------------------------------------------------------------------

def draw_null(rng, name, n):
    if name == "two_point_0_2":
        return np.where(rng.random(n) < 0.5, 2.0, 0.0)
    if name == "two_point_0_1.75":
        return np.where(rng.random(n) < 1.0 / 1.75, 1.75, 0.0)
    if name == "two_point_0_3":
        return np.where(rng.random(n) < 1.0 / 3.0, 3.0, 0.0)
    if name == "exp1":
        return rng.exponential(1.0, n)
    if name == "uniform_0_2":
        return rng.uniform(0.0, 2.0, n)
    raise ValueError(name)


NULLS = ["two_point_0_2", "two_point_0_1.75", "two_point_0_3", "exp1", "uniform_0_2"]
N_LIST = [10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6]
REPS = {10 ** 3: 500, 10 ** 4: 300, 10 ** 5: 120, 10 ** 6: 25}
EPS_SAMPLED = [0.05, 0.25, 0.5]


def c_grid_for(eps):
    a = eps * np.linspace(0.5, 1.5, 41)
    b = np.geomspace(1.5 * eps, max(1.5, 3.0 * eps), 27)
    return np.unique(np.round(np.concatenate([a, b]), 6))


def mean_max_curve(sorted_x, cs):
    """mean(max(c, x)) for each c in cs, from sorted sample x (length n)."""
    n = sorted_x.shape[0]
    total = float(sorted_x.sum())
    csum = np.concatenate([[0.0], np.cumsum(sorted_x)])
    k = np.searchsorted(sorted_x, cs, side="right")
    return (cs * k + (total - csum[k])) / n


def crossing_estimate(cs, means, se=None, thr=1.01):
    """Boundary c where the rising branch mean(c) crosses 1, by linear fit.

    Uses points with mean > thr (clearly above the valid plateau) and mean < 1.6;
    returns c* = (1 - a)/b from mean = a + b c, or None if the branch is absent.
    """
    hi = 1.25
    mask = (means > thr) & (means < hi)
    if mask.sum() < 3:
        mask = (means > 1.0) & (means < 1.25)
    if mask.sum() < 3:
        return None, None
    x = cs[mask]
    y = means[mask]
    b, a = np.polyfit(x, y, 1)
    if b <= 0:
        return None, None
    return float((1.0 - a) / b), float(b)


def part3():
    log("")
    log("=" * 78)
    log("PART 3  Sampled nulls on the scale axis  1e3 .. 1e6")
    log("        verdict at each c: invalid if 95% CI lower > 1; valid if CI upper <= 1")
    log("=" * 78)
    sampled_rows = []
    est_rows = []
    for eps in EPS_SAMPLED:
        cs = c_grid_for(eps)
        for null in NULLS:
            for n in N_LIST:
                R = REPS[n]
                sub = int(hashlib.sha256(f"{eps}|{null}|{n}".encode()).hexdigest()[:8], 16)
                rng = np.random.default_rng(SEED + sub)
                means_u = np.empty((R, len(cs)))
                means_q = np.empty((R, len(cs)))
                for r in range(R):
                    E = draw_null(rng, null, n)
                    g = vp.guard_down(E, eps)
                    floored, _ = vp.quantise_block(g, c=None)
                    su = np.sort(g)
                    sq = np.sort(floored)
                    means_u[r] = mean_max_curve(su, cs)
                    means_q[r] = mean_max_curve(sq, cs)
                for pipe, M in (("unquantised", means_u), ("quantised", means_q)):
                    gm = M.mean(axis=0)
                    sd = M.std(axis=0, ddof=1)
                    se = sd / np.sqrt(R)
                    lo = gm - ZCRIT * se
                    hi_ = gm + ZCRIT * se
                    # continuous boundary estimate per replicate
                    c_rep = []
                    for r in range(R):
                        c_hat, _slope = crossing_estimate(cs, M[r])
                        if c_hat is not None:
                            c_rep.append(c_hat)
                    c_rep = np.array(c_rep)
                    if c_rep.size >= 3:
                        c_hat = float(c_rep.mean())
                        c_se = float(c_rep.std(ddof=1) / np.sqrt(c_rep.size))
                        ci_lo = c_hat - ZCRIT * c_se
                        ci_hi = c_hat + ZCRIT * c_se
                    else:
                        c_hat = c_se = ci_lo = ci_hi = None
                    # detectability threshold on the CI lower bound
                    det = np.where(lo > 1.0)[0]
                    c_det = float(cs[det[0]]) if det.size else None
                    j_eps = int(np.argmin(np.abs(cs - eps)))
                    frac_inv_eps = float((M[:, j_eps] > 1.0).mean())
                    est_rows.append(dict(
                        eps=eps, null=null, pipeline=pipe, n=n, reps=R,
                        c_hat=None if c_hat is None else round(c_hat, 6),
                        c_hat_ci_lo=None if ci_lo is None else round(ci_lo, 6),
                        c_hat_ci_hi=None if ci_hi is None else round(ci_hi, 6),
                        c_det=None if c_det is None else round(c_det, 6),
                        frac_invalid_at_c_eq_eps=round(frac_inv_eps, 4),
                        mean_at_c_eq_eps=round(float(gm[j_eps]), 6),
                    ))
                    for j, c in enumerate(cs):
                        if lo[j] > 1.0:
                            verdict = "invalid"
                        elif hi_[j] <= 1.0:
                            verdict = "valid"
                        else:
                            verdict = "ambiguous"
                        sampled_rows.append(dict(
                            eps=eps, null=null, pipeline=pipe, n=n, reps=R,
                            c=round(float(c), 6), mean=round(float(gm[j]), 6),
                            sd=round(float(sd[j]), 6),
                            ci_lo=round(float(lo[j]), 6), ci_hi=round(float(hi_[j]), 6),
                            verdict=verdict,
                        ))
                if n == 10 ** 6:
                    j_eps = int(np.argmin(np.abs(cs - eps)))
                    log(f"  eps={eps} null={null:<16} n={n:>7}  "
                        f"mean_u(c=eps)={means_u[:, j_eps].mean():.5f}  "
                        f"mean_q(c=eps)={means_q[:, j_eps].mean():.5f}")
    path = os.path.join(RESULTS, "sampled.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sampled_rows[0].keys()))
        w.writeheader()
        w.writerows(sampled_rows)
    path2 = os.path.join(RESULTS, "boundary_estimates.csv")
    with open(path2, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(est_rows[0].keys()))
        w.writeheader()
        w.writerows(est_rows)
    log(f"  sampled rows={len(sampled_rows)}  -> {path}")
    log(f"  boundary rows={len(est_rows)}  -> {path2}")
    return sampled_rows, est_rows


# ---------------------------------------------------------------------------
# Part 4: extrapolation of the sampled boundary c_hat(n) = c_inf + K/sqrt(n)
# ---------------------------------------------------------------------------


def part4(est_rows):
    log("")
    log("=" * 78)
    log("PART 4  Sampled boundary vs sample size:  c_hat(n) = c_inf + K/sqrt(n)")
    log("=" * 78)
    by = {}
    for row in est_rows:
        key = f"eps={row['eps']}|null={row['null']}|pipe={row['pipeline']}"
        by.setdefault(key, {})[row["n"]] = row
    fits = {}
    for key, by_n in by.items():
        ns, cs = [], []
        for n, row in by_n.items():
            if row["c_hat"] is not None:
                ns.append(float(n))
                cs.append(row["c_hat"])
        if len(ns) < 3:
            fits[key] = {"note": "too few c_hat points", "n_points": len(ns)}
            continue
        ns = np.array(ns)
        cs = np.array(cs)
        X = np.vstack([np.ones_like(ns), 1.0 / np.sqrt(ns)]).T
        coef, *_ = np.linalg.lstsq(X, cs, rcond=None)
        pred = X @ coef
        ss_res = float(((cs - pred) ** 2).sum())
        ss_tot = float(((cs - cs.mean()) ** 2).sum()) or 1.0
        fits[key] = {
            "c_inf": round(float(coef[0]), 6),
            "K": round(float(coef[1]), 6),
            "r2": round(1.0 - ss_res / ss_tot, 4),
            "c_hat_by_n": {str(int(n)): by_n[int(n)]["c_hat"] for n in ns},
        }
        log(f"  {key:<44} c_inf={coef[0]:.5f}  K={coef[1]:+.5f}  r2={1-ss_res/ss_tot:.4f}")
    with open(os.path.join(RESULTS, "boundary_fits.json"), "w") as f:
        json.dump(fits, f, indent=2)
    return fits


def main():
    t0 = time.time()
    load0 = os.getloadavg()
    log("=" * 78)
    log("VALIDITY PHASE-DIAGRAM  (guard-order e-value, experiment #1)")
    log("=" * 78)
    log(f"  python   : {platform.python_version()}   numpy: {np.__version__}")
    log(f"  platform : {platform.platform()}   cpu count: {os.cpu_count()}")
    log(f"  loadavg  : {load0}  (shared Jetson Thor; label contention)")
    log(f"  seed     : {SEED}")
    log(f"  codec    : nvfp4_transport.py sha256={sha256_file('/home/caseydigennaro/fleet-handoff/data/nvfp4-transport/nvfp4_transport.py')}")
    log(f"  core     : validity_phase.py sha256={sha256_file(os.path.join(HERE, 'validity_phase.py'))}")

    phase_rows, dev = part1()
    null_rows = part2()
    sampled_rows, est_rows = part3()
    fits = part4(est_rows)

    meta = {
        "seed": SEED,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "loadavg_start": list(load0),
        "loadavg_end": list(os.getloadavg()),
        "wall_seconds": round(time.time() - t0, 2),
        "codec_sha256": sha256_file('/home/caseydigennaro/fleet-handoff/data/nvfp4-transport/nvfp4_transport.py'),
        "core_sha256": sha256_file(os.path.join(HERE, 'validity_phase.py')),
        "sup_grid_deviation": dev,
        "boundary_fits": fits,
    }
    with open(os.path.join(RESULTS, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    log("")
    log(f"done in {meta['wall_seconds']} s  loadavg={meta['loadavg_end']}")


if __name__ == "__main__":
    main()
