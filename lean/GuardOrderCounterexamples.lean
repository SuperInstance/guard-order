import Mathlib

/-!
# The negative side of the guard-order lemma

Why the guarded order is necessary: the bare clamp is an upward step at 0, a
non-negative downward quantiser fixes 0, and a clamp above `ε` breaks the affine
bound. These are the pointwise mechanisms behind the §4 boundary-null failures
in `theory-nvfp4-evalues.md`. Companion to `GuardOrder.lean` (the positive lemma).
-/

open Real

/-- The bare clamp raises `0` to `ε > 0`: it is an upward step at the origin. -/
theorem bare_clamp_upward_at_zero (ε : ℝ) (hε : 0 < ε) :
    max ε (0 : ℝ) > 0 := by
  rw [max_eq_left (le_of_lt hε)]
  exact hε

/-- A non-negative downward map fixes `0`, so the bare clamp `max(ε, Q(·))`
violates the pointwise contract `h(x) ≤ x` at `x = 0`. -/
theorem bare_floor_clamp_breaks_contract
    (ε : ℝ) (hε : 0 < ε) (Q : ℝ → ℝ)
    (hQdown : ∀ y, 0 ≤ y → Q y ≤ y) (hQnonneg : ∀ y, 0 ≤ y → 0 ≤ Q y) :
    ∃ x, 0 ≤ x ∧ max ε (Q x) > x := by
  refine ⟨0, le_rfl, ?_⟩
  have hQ0 : Q 0 = 0 := le_antisymm (hQdown 0 le_rfl) (hQnonneg 0 le_rfl)
  rw [hQ0]
  exact bare_clamp_upward_at_zero ε hε

/-- A clamp above `ε` breaks the affine guard bound at `x = 0`: the affine guard
`(1-ε)x + ε` has range `[ε, ∞)`, so it cannot dominate a clamp `c > ε`. -/
theorem clamp_above_eps_breaks_bound
    (ε c : ℝ) (_hε1 : ε < 1) (hc : ε < c)
    (Q G : ℝ → ℝ) (hQnonneg : ∀ y, 0 ≤ y → 0 ≤ Q y)
    (hGnonneg : ∀ z, 0 ≤ z → 0 ≤ G z) :
    max c (Q (G 0)) > (1 - ε) * 0 + ε := by
  have hG0 : 0 ≤ G 0 := hGnonneg 0 le_rfl
  have hQ0 : 0 ≤ Q (G 0) := hQnonneg (G 0) hG0
  have hmax : c ≤ max c (Q (G 0)) := le_max_left c (Q (G 0))
  have hbound : (1 - ε) * 0 + ε = ε := by ring
  rw [hbound]
  linarith

/-- The boundary-null arithmetic: for `E ∈ {0, 2}` with `P(E=2)=1/2` (so `E[E]=1`),
the bare clamp `f = max(ε, floor(E))` has `f(0)=ε`, `f(2)=2`, hence
`E[f] = (ε+2)/2 = 1 + ε/2 > 1` — a genuine validity failure, no asymptotics. -/
theorem boundary_null_bare_clamp_expectation (ε : ℝ) (hε : 0 < ε) :
    (ε + 2) / 2 > 1 := by
  linarith

#print axioms bare_floor_clamp_breaks_contract
#print axioms clamp_above_eps_breaks_bound
