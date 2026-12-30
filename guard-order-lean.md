# The guard-order lemma, machine-checked (north-star A, first step)

*2026-12-29. The fleet's own mathematics, checked on the Thor (Lean 4.34.1 aarch64 + Mathlib at the
challenge pin `d13f23b…`). This is the keystone of `reports/north-star-2026-12-29.md`: from auditing
others' formal claims to owning a machine-checked result.*

## What was formalized

The **pointwise core of Theorem 1** from `reports/theory-nvfp4-evalues.md` (the guard-order lemma for
quantised e-values). Three theorems in `GuardOrder.lean`:

1. `affine_guard_dominates_clamp` — for `x ≥ 0`, `ε < 1`, `c ≤ ε`: `c ≤ (1-ε)x + ε`. (The affine guard's
   range `[ε,∞)` dominates any clamp `c ≤ ε`.)
2. `guard_order_pointwise` — the main lemma: with `Q` downward (`Q y ≤ y`, **no monotonicity assumed**),
   `G` non-negative and `G z ≤ (1-ε)z + ε`, `c ∈ [0,ε]`, `x ≥ 0`:
   `0 ≤ max(c, Q(G x)) ≤ (1-ε)x + ε`.
3. `guard_order_no_monotonicity_needed` — the upper-bound corollary (the memo's guard→floor→clamp order
   is valid; the quantiser may be data-dependent).

## Verification (real output)

```
$ lake env lean GuardOrder.lean        # exit 0, no errors, no warnings
'affine_guard_dominates_clamp' depends on axioms: [propext, Classical.choice, Quot.sound]
'guard_order_pointwise' depends on axioms: [propext, Classical.choice, Quot.sound]
'guard_order_no_monotonicity_needed' depends on axioms: [propext, Classical.choice, Quot.sound]
```

Only Mathlib's three standard axioms — **no `sorryAx`, no custom axioms**. The proof is complete.

## Where it lives

- Working file: `~/lean-probe/bridge/GuardOrder.lean` (the bridge workspace pins the challenge's Mathlib).
- Durable copy: `~/fleet-handoff/lean-proofs/GuardOrder.lean`.
- Reproduce: `export PATH=$HOME/.elan/bin:$PATH; cd ~/lean-probe/bridge && lake env lean GuardOrder.lean`.

## What this does and does not establish

- It establishes the **pointwise validity contract** `H ≤ (1-ε)x + ε` rigorously, including the remark
  that no monotonicity of the quantiser is needed (so a per-block amax scale / dithered code path is
  covered).
- It does **not** yet formalize the measure-theoretic expectation step `E[H] ≤ (1-ε)E[E] + ε ≤ 1`
  (needs `MeasureTheory.integral` monotonicity) — that is the next step, and the boundary-null
  counterexamples of §4 (e.g. `max(ε, q↓(E))` on `E ∈ {0,2}`) as Lean `example`s.
- The novelty scan rates the lemma INCREMENTAL; this claims no novelty. The value is that it is now
  *ours, correct, and machine-checked* — the validity lemma a systems paper can cite.
