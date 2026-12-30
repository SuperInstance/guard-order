#!/usr/bin/env python3
"""Re-derive the report's headline numbers from the result files (verification)."""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")

pt = list(csv.DictReader(open(os.path.join(R, "phase_table.csv"))))
nb = list(csv.DictReader(open(os.path.join(R, "null_boundaries.csv"))))
be = list(csv.DictReader(open(os.path.join(R, "boundary_estimates.csv"))))
fits = json.load(open(os.path.join(R, "boundary_fits.json")))
meta = json.load(open(os.path.join(R, "meta.json")))

print("phase_table rows:", len(pt))
print("valid_unq:", sum(int(r["valid_unq"]) for r in pt),
      "valid_quant:", sum(int(r["valid_quant"]) for r in pt))
viol = [r for r in pt if (int(r["valid_unq"]) != (float(r["c"]) <= float(r["eps"]) + 1e-15))
        or (int(r["valid_quant"]) != (float(r["c"]) <= float(r["eps"]) + 1e-15))]
print("classification disagreements with c<=eps:", len(viol))
print("sup deviation from analytic:", meta["sup_grid_deviation"])
print()
print("null_boundaries (eps=0.25):")
for r in nb:
    if float(r["eps"]) == 0.25:
        print(f"  x={r['x']:<5} loss={r['loss']:<8} c_u={r['c_boundary_unq']} c_q={r['c_boundary_quant']} shift={r['shift']} ({100*float(r['shift_over_eps']):.1f}% eps)")
print()
print("sampled boundary at n=1e6 (two-point nulls):")
for r in be:
    if r["n"] == "1000000" and r["null"].startswith("two_point"):
        print(f"  eps={r['eps']:<5}{r['null']:<17}{r['pipeline']:<12} c_hat={r['c_hat']:<9} CI=[{r['c_hat_ci_lo']},{r['c_hat_ci_hi']}] frac_inv@eps={r['frac_invalid_at_c_eq_eps']}")
print()
print("extrapolated c_inf (two-point nulls):")
for k, v in fits.items():
    if "two_point" in k and "c_inf" in v:
        print(f"  {k:<46} c_inf={v['c_inf']}")
