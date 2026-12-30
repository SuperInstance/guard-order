# guard-order

**The validity lemma for quantised e-values, machine-checked — and a numerical verifier that
mirrors it.** Part of the SuperInstance fleet's trust pipeline for agentic science.

When an e-value (a non-negative random variable with `E[E] ≤ 1` under the null) is transported
through a low-precision pipeline — here NVFP4 / E2M1 — validity can break. The **guard-order lemma**
gives the exact pointwise contract that keeps it valid, and shows which naive pipelines fail on an
explicit boundary null (no asymptotics, no simulation).

## What's here

- `lean/GuardOrder.lean` — the pointwise core of Theorem 1, formalized in **Lean 4.34.1 + Mathlib**.
  Three theorems: `affine_guard_dominates_clamp`, `guard_order_pointwise`,
  `guard_order_no_monotonicity_needed`. Elaborates with **exit 0**; `#print axioms` shows only
  `[propext, Classical.choice, Quot.sound]` — no `sorryAx`, no custom axioms. Notably, **no
  monotonicity of the quantiser is assumed**, so a data-dependent per-block scale is covered.
- `verifier/guard_order.py` + `verifier/test_guard_order.py` — a standard-library Python checker
  that reproduces the contract on the E2M1 grid and the boundary-null counterexample
  (`max(ε, floor(E))` on `E ∈ {0,2}` gives `E[f] = 1 + ε/2 > 1`; the guarded pipeline passes).
  **44 tests pass.** Built by a local-inference agent (qwen3-coder) from a failing-test spec.
- `guard-order-lean.md` — the record: what was formalized, the real elaboration output, what it does
  and does not establish.

## The contract (informal)

For `x ≥ 0`, `ε ∈ (0,1)`, clamp `c ∈ [0,ε]`, a downward quantiser `Q` (`Q y ≤ y`) and a
downward-computed guard `G` (`G z ≤ (1−ε)z + ε`):

```
0 ≤ max(c, Q(G x)) ≤ (1−ε)x + ε
```

The only upward step is the clamp, and it is safe exactly when `c ≤ ε` (the affine guard's range is
`[ε,∞)`). Taking expectations gives `E[H] ≤ (1−ε)E[E] + ε ≤ 1`, so `H` is an e-value. The
measure-theoretic expectation step is the next formalization target.

## Reproduce

```bash
# Lean (needs elan + Lean 4.34.1 + Mathlib at the pinned rev)
cd lean && lake env lean GuardOrder.lean
# Python verifier
cd verifier && python3 -m pytest -q test_guard_order.py
```

## Status / honesty

The novelty scan rates the lemma INCREMENTAL; this claims no novelty. The value is that the validity
lemma is now **correct, sharp, machine-checked, and owned** — usable as the validity lemma of a
systems paper on anytime-valid inference under quantization.

**Complete (all machine-checked, axioms only `[propext, Classical.choice, Quot.sound]`):**
- `lean/GuardOrder.lean` — the pointwise contract.
- `lean/GuardOrderExpectation.lean` — the expectation step `E[H] ≤ 1` (H is an e-value).
- `lean/GuardOrderCounterexamples.lean` — the negative side: the bare clamp is an upward step at 0,
  a non-negative downward quantiser fixes 0, a clamp above `ε` breaks the affine bound, and the
  boundary-null arithmetic `(ε+2)/2 = 1 + ε/2 > 1`.

MIT.
