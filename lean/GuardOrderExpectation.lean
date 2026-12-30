import Mathlib

/-!
# The guard-order lemma, pointwise core + expectation corollary

Self-contained: the pointwise core (from GuardOrder.lean) plus the
measure-theoretic expectation step. The fleet's own mathematics, machine-checked
on the Thor (Lean 4.34.1 + Mathlib).
-/

open Real MeasureTheory

theorem affine_guard_dominates_clamp
    (x ε c : ℝ) (hx : 0 ≤ x) (hε1 : ε < 1) (hcε : c ≤ ε) :
    c ≤ (1 - ε) * x + ε := by
  have hε' : 0 ≤ 1 - ε := by linarith
  have hbound : ε ≤ (1 - ε) * x + ε := by
    have : 0 ≤ (1 - ε) * x := mul_nonneg hε' hx
    linarith
  exact le_trans hcε hbound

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

/-- The affine guard has expectation `≤ 1` when `E[E] ≤ 1`, `ε ∈ [0,1]`,
over a probability measure. -/
theorem affine_expectation_bound
    {α : Type*} [MeasurableSpace α] {μ : Measure α} [IsProbabilityMeasure μ]
    (E : α → ℝ) (hEint : Integrable E μ) (hEE : ∫ x, E x ∂μ ≤ 1)
    (ε : ℝ) (_hε0 : 0 ≤ ε) (hε1 : ε ≤ 1) :
    ∫ x, (1 - ε) * E x + ε ∂μ ≤ 1 := by
  have h1 : ∫ x, (1 - ε) * E x + ε ∂μ = (1 - ε) * ∫ x, E x ∂μ + ε := by
    rw [integral_add (hEint.const_mul (1 - ε)) (integrable_const ε)]
    rw [integral_const_mul, integral_const]
    simp
  rw [h1]
  have h2 : (1 - ε) * ∫ x, E x ∂μ ≤ (1 - ε) * 1 :=
    mul_le_mul_of_nonneg_left hEE (by linarith)
  linarith

/-- **Guard-order expectation corollary.** `H = max(c, Q(G(E)))` has `E[H] ≤ 1`:
it is an e-value. -/
theorem guard_order_expectation
    {α : Type*} [MeasurableSpace α] {μ : Measure α} [IsProbabilityMeasure μ]
    (E : α → ℝ) (hE0 : ∀ᵐ x ∂μ, 0 ≤ E x) (hEint : Integrable E μ)
    (hEE : ∫ x, E x ∂μ ≤ 1)
    (ε c : ℝ) (hε0 : 0 < ε) (hε1 : ε < 1) (hc0 : 0 ≤ c) (hcε : c ≤ ε)
    (Q G : ℝ → ℝ)
    (hQ : ∀ y, 0 ≤ y → Q y ≤ y)
    (hG : ∀ z, 0 ≤ z → G z ≤ (1 - ε) * z + ε)
    (hGnonneg : ∀ z, 0 ≤ z → 0 ≤ G z)
    (hHint : Integrable (fun x => max c (Q (G (E x)))) μ) :
    ∫ x, max c (Q (G (E x))) ∂μ ≤ 1 := by
  have hpoint : ∀ᵐ x ∂μ, max c (Q (G (E x))) ≤ (1 - ε) * E x + ε := by
    filter_upwards [hE0] with x hx
    exact (guard_order_pointwise (E x) ε c hx hε0 hε1 hc0 hcε Q G hQ hG hGnonneg).2
  have hboundint : Integrable (fun x => (1 - ε) * E x + ε) μ :=
    (hEint.const_mul (1 - ε)).add (integrable_const ε)
  calc
    ∫ x, max c (Q (G (E x))) ∂μ
        ≤ ∫ x, (1 - ε) * E x + ε ∂μ :=
          integral_mono_ae hHint hboundint hpoint
    _ ≤ 1 := affine_expectation_bound E hEint hEE ε (le_of_lt hε0) (le_of_lt hε1)

#print axioms guard_order_expectation
