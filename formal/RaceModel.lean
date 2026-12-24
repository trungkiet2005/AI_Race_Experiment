import Mathlib

/-! Checks for `paper/journal_tis/main.tex` and `scripts/build_tis_numbers_and_figures.py`. -/

namespace RaceModel
open Finset

/-- Payoff of one race at true risk `p`: the winner or a tied firm loses everything with probability
`p` times its share of Unsafe rounds; the loser keeps its stage payoff. -/
def payoff (win : Bool) (stage prize share p : ℝ) : ℝ :=
  if win then (stage + prize) * (1 - p * share) else stage

def expected {ι : Type*} (s : Finset ι) (w stage prize share : ι → ℝ) (win : ι → Bool) (p : ℝ) : ℝ :=
  ∑ i ∈ s, w i * payoff (win i) (stage i) (prize i) (share i) p

/-- Two exact payoff matrices, at risks 0.1 and 0.9, determine every other one. -/
theorem expected_affine {ι : Type*} (s : Finset ι) (w stage prize share : ι → ℝ) (win : ι → Bool)
    (p : ℝ) :
    expected s w stage prize share win p =
      (1 - (p - 0.1) / 0.8) * expected s w stage prize share win 0.1
        + (p - 0.1) / 0.8 * expected s w stage prize share win 0.9 := by
  unfold expected
  rw [mul_sum, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  cases h : win i <;> simp [payoff] <;> ring

/-- A continuous Unsafe rate that starts at or above one half and ends below it crosses one half
inside the bracket, so bisection on the bracket is sound. -/
theorem crossing_exists (f : ℝ → ℝ) (lo hi : ℝ) (h : lo ≤ hi) (hf : ContinuousOn f (Set.Icc lo hi))
    (a : 1 / 2 ≤ f lo) (b : f hi < 1 / 2) : ∃ p ∈ Set.Icc lo hi, f p = 1 / 2 :=
  intermediate_value_Icc' h hf ⟨b.le, a⟩

/-- If the rate is decreasing the crossing is unique. -/
theorem crossing_unique (f : ℝ → ℝ) (lo hi p q : ℝ) (hf : StrictAntiOn f (Set.Icc lo hi))
    (hp : p ∈ Set.Icc lo hi) (hq : q ∈ Set.Icc lo hi) (a : f p = 1 / 2) (b : f q = 1 / 2) : p = q :=
  hf.injOn hp hq (a.trans b.symm)

/-- A straight line through the bracket need not cross where the curve does. -/
theorem linear_interpolation_can_miss :
    ∃ f : ℝ → ℝ, StrictAntiOn f (Set.Icc 0 1) ∧ f 0 = 1 ∧ f 1 = 0 ∧ f (1 / 2) ≠ 1 / 2 := by
  refine ⟨fun x => 1 - x ^ 2, ?_, by norm_num, by norm_num, by norm_num⟩
  intro x hx y _ hxy
  have := hx.1
  simp only
  nlinarith

/-- Printed best-response values: 5/9, 1/9 against Always Safe and 1, 8/9 against Always Unsafe
give contrasts 44.4 and 77.8 and an interaction of 33.3 (not 33.4) points. -/
theorem interaction : ((8 / 9 - 1 / 9) - (1 - 5 / 9) : ℚ) = 1 / 3 := by norm_num

/-- Progress is one per round plus one half per Unsafe choice: ahead means more Unsafe choices. -/
theorem ahead_iff (n u v : ℝ) : n + u / 2 > n + v / 2 ↔ u > v := by
  constructor <;> intro h <;> linarith

end RaceModel

#print axioms RaceModel.expected_affine
#print axioms RaceModel.crossing_exists
#print axioms RaceModel.crossing_unique
#print axioms RaceModel.linear_interpolation_can_miss
#print axioms RaceModel.interaction
#print axioms RaceModel.ahead_iff
