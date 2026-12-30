import Mathlib

/-!
# The guard-order lemma for quantised e-values (pointwise core)

Formalisation of the pointwise core of Theorem 1 from
`fleet-handoff/reports/theory-nvfp4-evalues.md`. This is the fleet's own
mathematics, machine-checked on the Thor (Lean 4.34.1 + Mathlib at the
challenge pin). The measure-theoretic expectation corollary is a separate step.

The validity contract for a quantised e-value pipeline is pointwise: the
transformed value must be dominated by the affine guard `(1-ε)x + ε`. The only
upward step is the clamp `max(c, ·)`, and it is safe exactly when `c ≤ ε`, because
the affine guard has range `[ε, ∞)`.
-/

open Real

/-- The affine guard dominates any clamp `c ≤ ε` on non-negative inputs. -/
theorem affine_guard_dominates_clamp
    (x ε c : ℝ) (hx : 0 ≤ x) (hε1 : ε < 1) (hcε : c ≤ ε) :
    c ≤ (1 - ε) * x + ε := by
  have hε' : 0 ≤ 1 - ε := by linarith
  have hbound : ε ≤ (1 - ε) * x + ε := by
    have : 0 ≤ (1 - ε) * x := mul_nonneg hε' hx
    linarith
  exact le_trans hcε hbound

/-- **Pointwise guard-order lemma (Theorem 1, pointwise core).**
Let `x ≥ 0`, `ε ∈ (0,1)`, `c ∈ [0,ε]`. Let `Q` be any downward map
(`Q y ≤ y` for `y ≥ 0`; monotonicity is *not* assumed) and `G` any
non-negative map with `G z ≤ (1-ε)z + ε` (a downward-computed guard).
Then `H = max(c, Q(G x))` satisfies `0 ≤ H ≤ (1-ε)x + ε`. -/
theorem guard_order_pointwise
    (x ε c : ℝ) (hx : 0 ≤ x) (_hε0 : 0 < ε) (hε1 : ε < 1)
    (hc0 : 0 ≤ c) (hcε : c ≤ ε)
    (Q G : ℝ → ℝ)
    (hQ : ∀ y, 0 ≤ y → Q y ≤ y)
    (hG : ∀ z, 0 ≤ z → G z ≤ (1 - ε) * z + ε)
    (hGnonneg : ∀ z, 0 ≤ z → 0 ≤ G z) :
    0 ≤ max c (Q (G x)) ∧ max c (Q (G x)) ≤ (1 - ε) * x + ε := by
  have hGx : G x ≤ (1 - ε) * x + ε := hG x hx
  have hGx0 : 0 ≤ G x := hGnonneg x hx
  have hQx : Q (G x) ≤ G x := hQ (G x) hGx0
  have hc : c ≤ (1 - ε) * x + ε :=
    affine_guard_dominates_clamp x ε c hx hε1 hcε
  constructor
  · exact le_trans hc0 (le_max_left c (Q (G x)))
  · apply max_le hc
    linarith

/-- Corollary: the memo's order (guard → floor → clamp) is valid, and the
pointwise bound is exactly the affine guard. No monotonicity of `Q` is used. -/
theorem guard_order_no_monotonicity_needed
    (x ε c : ℝ) (hx : 0 ≤ x) (hε0 : 0 < ε) (hε1 : ε < 1)
    (hc0 : 0 ≤ c) (hcε : c ≤ ε)
    (Q G : ℝ → ℝ)
    (hQ : ∀ y, 0 ≤ y → Q y ≤ y)
    (hG : ∀ z, 0 ≤ z → G z ≤ (1 - ε) * z + ε)
    (hGnonneg : ∀ z, 0 ≤ z → 0 ≤ G z) :
    max c (Q (G x)) ≤ (1 - ε) * x + ε :=
  (guard_order_pointwise x ε c hx hε0 hε1 hc0 hcε Q G hQ hG hGnonneg).2

#print axioms affine_guard_dominates_clamp
#print axioms guard_order_pointwise
#print axioms guard_order_no_monotonicity_needed
