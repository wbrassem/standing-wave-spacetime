/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Cayley.EigenmodeSubdivision
import StandingWave.Complex.ComplexInterference

/-!
# Finite superpositions under midpoint subdivision

Each field in the sum includes its coefficient. Frequencies may be signed,
repeated or zero. No independence or orthogonality is required. The bound
depends on the supplied decomposition and can overestimate the error when
the contributions cancel.
-/

namespace StandingWave

open Filter Topology

variable {V J : Type*}

/-- A finite sum of continuous modes with specified real frequencies. -/
noncomputable def modeTrajectory (S : Finset J) (ω : J → ℝ)
    (φ : J → V → ℂ) (t : ℝ) (v : V) : ℂ :=
  ∑ j ∈ S, Complex.exp ((t : ℂ) * (-Complex.I * (ω j : ℂ))) * φ j v

/-- The initial condition is the pointwise sum of the mode fields. -/
theorem modeTrajectory_zero (S : Finset J) (ω : J → ℝ) (φ : J → V → ℂ) :
    modeTrajectory S ω φ 0 = ∑ j ∈ S, φ j := by
  funext v
  simp [modeTrajectory, Finset.sum_apply]

variable [Fintype V]

/-- The prescribed superposition solves the same network equation at all times. -/
theorem modeTrajectory_solves (network : OscillatorNetwork V) (κ : ℝ)
    (S : Finset J) (ω : J → ℝ) (φ : J → V → ℂ)
    (ha : ∀ j ∈ S, ∀ v, complex_network_coupling network κ (φ j) v =
      (ω j : ℂ) * φ j v) (t : ℝ) :
    network_schrodinger_at network κ (modeTrajectory S ω φ) t := by
  classical
  induction S using Finset.induction_on with
  | empty =>
    intro v
    refine ⟨0, ?_, ?_⟩
    · simpa only [modeTrajectory, Finset.sum_empty] using!
        (hasDerivAt_const t (0 : ℂ))
    · simp [modeTrajectory, complex_network_coupling, complex_network_adjacency]
  | @insert j S hj ih =>
    have hj' := network_schrodinger_eigenmode network κ (ω j : ℂ) (φ j)
      (ha j (Finset.mem_insert_self j S)) t
    have hs := ih (fun i hi => ha i (Finset.mem_insert_of_mem hi))
    have he : modeTrajectory (insert j S) ω φ = fun (s : ℝ) (v : V) =>
        Complex.exp ((s : ℂ) * (-Complex.I * (ω j : ℂ))) * φ j v +
          modeTrajectory S ω φ s v := by
      funext s v
      simp only [modeTrajectory, Finset.sum_insert hj]
    rw [he]
    exact hj'.add hs

/-- A single midpoint update respects addition of arbitrary complex fields. -/
theorem complex_network_midpoint_update_add (network : OscillatorNetwork V)
    (κ δ : ℝ) (x y : V → ℂ) :
    complex_network_midpoint_update network κ δ (x + y) =
      complex_network_midpoint_update network κ δ x +
      complex_network_midpoint_update network κ δ y := by
  have hs (z : V → ℂ) := (complex_network_midpoint_iff_update network κ δ z
    (complex_network_midpoint_update network κ δ z)).mpr rfl
  symm
  apply (complex_network_midpoint_iff_update network κ δ _ _).mp
  exact complex_network_midpoint_add network κ δ x y _ _ (hs x) (hs y)

/-- Subdivision commutes with a finite superposition, including the empty sum. -/
theorem midpointSubdivision_sum (network : OscillatorNetwork V) (κ h : ℝ)
    (N : ℕ) (S : Finset J) (φ : J → V → ℂ) :
    midpointSubdivision network κ h N (∑ j ∈ S, φ j) =
      ∑ j ∈ S, midpointSubdivision network κ h N (φ j) := by
  let U := complex_network_midpoint_update network κ (h / N)
  have hadd : ∀ x y, U (x + y) = U x + U y :=
    complex_network_midpoint_update_add network κ (h / N)
  have hz : U 0 = 0 := by
    have he := hadd 0 0
    rw [zero_add] at he
    exact add_left_cancel ((he.symm).trans (add_zero (U 0)).symm)
  let F : (V → ℂ) →+ (V → ℂ) :=
    { toFun := U
      map_zero' := hz
      map_add' := hadd }
  have hi (k : ℕ) : U^[k] (∑ j ∈ S, φ j) = ∑ j ∈ S, U^[k] (φ j) := by
    induction k with
    | zero => simp
    | succ k ih =>
      simp only [Function.iterate_succ_apply', ih]
      exact map_sum F (fun j => U^[k] (φ j)) S
  exact hi N

/-- Cubic frequency weight at one vertex for the chosen decomposition. -/
noncomputable def modeCubicWeight (S : Finset J) (ω : J → ℝ)
    (φ : J → V → ℂ) (v : V) : ℝ :=
  ∑ j ∈ S, |ω j| ^ 3 * ‖φ j v‖

/-- A finite field error bound for a superposition at any vertex. -/
theorem midpointSubdivision_modes_error (network : OscillatorNetwork V)
    (κ h : ℝ) (S : Finset J) (ω : J → ℝ) (φ : J → V → ℂ)
    (ha : ∀ j ∈ S, ∀ v, complex_network_coupling network κ (φ j) v =
      (ω j : ℂ) * φ j v) (N : ℕ) (hN : 0 < N) (v : V) :
    ‖midpointSubdivision network κ h N (∑ j ∈ S, φ j) v - modeTrajectory S ω φ h v‖ ≤
      |h| ^ 3 / (12 * (N : ℝ) ^ 2) * modeCubicWeight S ω φ v := by
  rw [midpointSubdivision_sum, Finset.sum_apply, modeTrajectory,
    ← Finset.sum_sub_distrib, modeCubicWeight, Finset.mul_sum]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum ?_)
  intro j hj
  refine (midpointSubdivision_eigenmode_error network κ h (ω j) (φ j)
    (ha j hj) N hN v).trans ?_
  rw [abs_mul, mul_pow]
  exact le_of_eq (by ring)

/-- With time and the finite mode family fixed, the actual subdivided fields
converge to the continuous superposition as the step count tends to infinity. -/
theorem midpointSubdivision_modes_tendsto (network : OscillatorNetwork V)
    (κ h : ℝ) (S : Finset J) (ω : J → ℝ) (φ : J → V → ℂ)
    (ha : ∀ j ∈ S, ∀ v, complex_network_coupling network κ (φ j) v =
      (ω j : ℂ) * φ j v) :
    Tendsto (fun N => midpointSubdivision network κ h N (∑ j ∈ S, φ j))
      atTop (𝓝 (modeTrajectory S ω φ h)) := by
  apply tendsto_pi_nhds.mpr
  intro v
  have hi : Tendsto (fun N : ℕ => (N : ℝ)⁻¹) atTop (𝓝 0) :=
    (tendsto_inv_atTop_zero : Tendsto (fun x : ℝ => x⁻¹) atTop (𝓝 0)).comp
      tendsto_natCast_atTop_atTop
  have hb : Tendsto (fun N : ℕ =>
      |h| ^ 3 / (12 * (N : ℝ) ^ 2) * modeCubicWeight S ω φ v) atTop (𝓝 0) := by
    have he : (fun N : ℕ => |h| ^ 3 / (12 * (N : ℝ) ^ 2) * modeCubicWeight S ω φ v) =
        fun N : ℕ => (|h| ^ 3 / 12 * modeCubicWeight S ω φ v) * ((N : ℝ)⁻¹) ^ 2 := by
      funext N
      rw [div_eq_mul_inv, mul_inv_rev, inv_pow]
      ring
    rw [he]
    simpa using (hi.pow 2).const_mul (|h| ^ 3 / 12 * modeCubicWeight S ω φ v)
  apply tendsto_iff_norm_sub_tendsto_zero.mpr
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hb ?_ ?_
  · exact Eventually.of_forall fun _ => norm_nonneg _
  · exact (eventually_gt_atTop (0 : ℕ)).mono fun N hN =>
      midpointSubdivision_modes_error network κ h S ω φ ha N hN v

end StandingWave
