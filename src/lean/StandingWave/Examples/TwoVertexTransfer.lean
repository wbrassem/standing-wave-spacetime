/-
Copyright (c) 2027 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Examples.TwoVertexComparison
import StandingWave.Wave.VertexEdgeEvolution

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# First complete transfer on a single edge

Use the two-vertex graph with the vertex-edge generator. The rate κ scales
both first-order equations. Transfer means arrival at the reflected unit
pulse with every edge entry zero. The associated speed measures completion
of this transfer and makes no assertion about the onset of a signal.
-/

namespace StandingWave.TwoVertexTransfer

open StandingWave.VertexEdge StandingWave.TwoVertexComparison

noncomputable section

/-- A unit vertex pulse with all edge entries zero. -/
def localized (i : Fin 2) : VertexEdge.State (Fin 2) :=
  (fun v => if v = i then 1 else 0, 0)

/-- The displacement at vertex 1 in unit-rate time. -/
def arrival (t : ℝ) : ℝ := (1 - Real.cos (Real.sqrt 2 * t)) / 2

/-- The ordered edge entry from vertex 1 to vertex 0. -/
def current (t : ℝ) : ℝ := Real.sin (Real.sqrt 2 * t) * Real.sqrt 2 / 2

/-- Both vertex values and both orientations of the edge. -/
def profile (t : ℝ) : VertexEdge.State (Fin 2) :=
  (fun v => if v = 0 then 1 - arrival t else arrival t,
   fun v w => if v = w then 0 else if v = 0 then -current t else current t)

private theorem arrival_deriv (t : ℝ) : HasDerivAt arrival (current t) t := by
  have h := ((((hasDerivAt_id' t).const_mul (Real.sqrt 2)).cos).const_sub (1 : ℝ)).div_const 2
  unfold arrival current
  convert h using 1
  ring

private theorem current_deriv (t : ℝ) :
    HasDerivAt current (Real.cos (Real.sqrt 2 * t)) t := by
  have h := ((((hasDerivAt_id' t).const_mul (Real.sqrt 2)).sin).mul_const
    (Real.sqrt 2)).div_const 2
  unfold current
  convert h using 1
  have hs := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)
  linear_combination -(Real.cos (Real.sqrt 2 * t) / 2) * hs

/-- Direct substitution in the two first-order laws, including the diagonal entries. -/
theorem profile_evolves (t : ℝ) :
    EvolvesAt network (fun s => (profile s).1) (fun s => (profile s).2) t := by
  constructor
  · intro v
    simp only [VertexEdge.adjoint, networkNeighborSum, Finset.sum_filter, Fin.sum_univ_succ]
    fin_cases v
    · norm_num [network, profile]
      convert (arrival_deriv t).const_sub (1 : ℝ) using 1
    · norm_num [network, profile]
      convert arrival_deriv t using 1
      ring
  · intro v w
    by_cases heq : v = w
    · subst w
      simpa [profile, VertexEdge.gradient] using! (hasDerivAt_const t (0 : ℝ))
    fin_cases v <;> fin_cases w <;> norm_num at heq
    all_goals norm_num [VertexEdge.gradient, network, profile]
    · convert (current_deriv t).neg using 1
      unfold arrival
      ring
    · convert current_deriv t using 1
      unfold arrival
      ring

private theorem profile_zero : profile 0 = localized 0 := by
  apply Prod.ext
  · funext v
    fin_cases v <;> norm_num [profile, localized, arrival]
  · funext v w
    simp [profile, localized, current]

/-- The rate scales time in the unique P09g trajectory. -/
def trajectory (κ t : ℝ) : VertexEdge.State (Fin 2) :=
  VertexEdge.evolution network (localized 0) (κ * t)

/-- Scaling time multiplies the entire generator, including both field equations. -/
theorem trajectory_deriv (κ t : ℝ) :
    HasDerivAt (trajectory κ) (κ • evolutionOperator network (trajectory κ t)) t := by
  have he := (evolvesAt_iff_hasDerivAt network (VertexEdge.evolution network (localized 0))
    (κ * t)).mp (evolution_evolvesAt network (localized 0) (κ * t))
  have ht : HasDerivAt (fun s => κ * s) κ t := by
    simpa only [mul_one] using (hasDerivAt_id' t).const_mul κ
  exact he.scomp t ht

/-- Identify the explicit trigonometric solution by uniqueness. -/
theorem trajectory_eq_profile (κ t : ℝ) : trajectory κ t = profile (κ * t) := by
  have h := evolution_unique network (VertexEdge.evolution network (localized 0)) profile
    (evolution_evolvesAt network (localized 0)) profile_evolves 0
    ((evolution_zero network (localized 0)).trans profile_zero.symm)
  exact congrFun h (κ * t)

/-- Candidate first transfer time for positive rate. -/
def transferTime (κ : ℝ) : ℝ := Real.pi / (Real.sqrt 2 * κ)

theorem transferTime_pos {κ : ℝ} (hκ : 0 < κ) : 0 < transferTime κ := by
  unfold transferTime
  positivity

/-- The full state arrives, with no residual edge field. -/
theorem complete_transfer {κ : ℝ} (hκ : 0 < κ) :
    trajectory κ (transferTime κ) = localized 1 := by
  have phase : Real.sqrt 2 * (κ * transferTime κ) = Real.pi := by
    rw [← mul_assoc, mul_comm (Real.sqrt 2 * κ), transferTime,
      div_mul_cancel₀ _ (by positivity : Real.sqrt 2 * κ ≠ 0)]
  rw [trajectory_eq_profile]
  apply Prod.ext
  · funext v
    fin_cases v <;> norm_num [profile, localized, arrival, phase, Real.cos_pi]
  · funext v w
    simp [profile, localized, current, phase]

/-- Before the half-period the directed edge is still carrying a positive component. -/
theorem edge_positive_before_transfer {κ t : ℝ} (hκ : 0 < κ) (ht : 0 < t)
    (hearly : t < transferTime κ) : 0 < (trajectory κ t).2 1 0 := by
  have hu : Real.sqrt 2 * (κ * t) < Real.pi := by
    rw [← mul_assoc, mul_comm (Real.sqrt 2 * κ)]
    exact (lt_div_iff₀ (by positivity : 0 < Real.sqrt 2 * κ)).mp hearly
  have hs := Real.sin_pos_of_pos_of_lt_pi (by positivity : 0 < Real.sqrt 2 * (κ * t)) hu
  rw [trajectory_eq_profile]
  change 0 < current (κ * t)
  unfold current
  positivity

/-- Minimality among all strictly positive times. -/
theorem first_transfer {κ : ℝ} (hκ : 0 < κ) :
    IsLeast {t : ℝ | 0 < t ∧ trajectory κ t = localized 1} (transferTime κ) := by
  refine ⟨⟨transferTime_pos hκ, complete_transfer hκ⟩, ?_⟩
  rintro t ⟨ht, he⟩
  by_contra! hlt
  have hp := edge_positive_before_transfer hκ ht hlt
  rw [he] at hp
  exact (lt_irrefl (0 : ℝ)) hp

/-- Length divided by first transfer time, for a positive rate. -/
theorem transfer_speed (length : ℝ) {κ : ℝ} (hκ : 0 < κ) :
    length / transferTime κ = Real.sqrt 2 * κ * length / Real.pi := by
  unfold transferTime
  have hπ := Real.pi_pos
  field_simp

end

end StandingWave.TwoVertexTransfer
