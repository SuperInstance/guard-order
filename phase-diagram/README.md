# Validity phase-diagram (experiment #1)

Empirical phase diagram of the guard-order e-value `H = max(c, q_down_s(affine_guard_down(E)))`
in the `(eps, c)` plane: exact worst-case classification, the sharp boundary `c = eps`,
the NVFP4 null-specific boundary shift `L(x)/(x-1)`, and a `10^3 .. 10^6` sample-size axis.

* Full report: [`REPORT.md`](REPORT.md)
* Code: `validity_phase.py` (pipeline + codec + exact null means), `run_phase.py` (experiment),
  `test_validity_phase.py` (6 tests, incl. zero-diff vs the exact-rational transport harness),
  `summarize.py` (re-derive headline numbers from the CSV/JSON).
* Raw results: `results/` (`phase_table.csv`, `null_boundaries.csv`, `sampled.csv`,
  `boundary_estimates.csv`, `boundary_fits.json`, `meta.json`, `transcript.txt`).

Reproduce (CPU-only, deterministic seed 20261229, ~111 s on the Thor):

```
python3 test_validity_phase.py
python3 run_phase.py
python3 summarize.py
```

`validity_phase.py` imports the codec from the transport harness
(`~/fleet-handoff/data/nvfp4-transport/nvfp4_transport.py`); adjust the `sys.path` entry if
you run it from another checkout.
