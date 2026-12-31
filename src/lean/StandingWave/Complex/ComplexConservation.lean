/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Complex.ComplexAdjoint
import StandingWave.Complex.SchrodingerCorrespondence

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Conservation along network Schrödinger trajectories

Two solutions for the same network and coupling preserve their Hermitian
inner product. Pairing a solution with itself gives conservation of total
squared magnitude, also in the original real oscillator coordinates.

These results are conditional on the trajectory equations. They require
no normalization, time discretization or convergence hypothesis.
-/

namespace StandingWave

open scoped ComplexConjugate

variable {V : Type*} [Fintype V]

/-- The Schrödinger equation fixes the derivative at each vertex. -/
theorem network_schrodinger_at.hasDerivAt
    {network : OscillatorNetwork V} {κ : ℝ} {φ : ℝ → V → ℂ} {t : ℝ}
    (h : network_schrodinger_at network κ φ t) (v : V) :
    HasDerivAt (fun s => φ s v) (complex_network_generator network κ (φ t) v) t := by
  obtain ⟨z, hz, heq⟩ := h v
  unfold complex_network_generator
  rw [← heq, ← mul_assoc, neg_mul, Complex.I_mul_I, neg_neg, one_mul]
  exact hz

/-- The product rule for the Hermitian pairing of two fields.
The parameter is real, so conjugation commutes with differentiation. -/
theorem complex_field_inner_hasDerivAt
    (φ ψ : ℝ → V → ℂ) (u w : V → ℂ) (t : ℝ)
    (hφ : ∀ v, HasDerivAt (fun s => φ s v) (u v) t)
    (hψ : ∀ v, HasDerivAt (fun s => ψ s v) (w v) t) :
    HasDerivAt (fun s => complex_field_inner (φ s) (ψ s))
      (complex_field_inner u (ψ t) + complex_field_inner (φ t) w) t := by
  unfold complex_field_inner
  rw [← Finset.sum_add_distrib]
  refine HasDerivAt.fun_sum
    (u := Finset.univ)
    (A := fun v s => conj (φ s v) * ψ s v)
    (A' := fun v => conj (u v) * ψ t v + conj (φ t v) * w v) ?_
  intro v _
  have hc : HasDerivAt (fun s => conj (φ s v)) (conj (u v)) t :=
    Complex.conjCLE.toContinuousLinearMap.hasFDerivAt.comp_hasDerivAt t (hφ v)
  exact hc.mul (hψ v)

/-- At a time when both fields satisfy the same equation, skew-adjointness
cancels the two contributions to the derivative of their inner product. -/
theorem network_schrodinger_inner_hasDerivAt_zero
    (network : OscillatorNetwork V) (κ : ℝ) (φ ψ : ℝ → V → ℂ) (t : ℝ)
    (hφ : network_schrodinger_at network κ φ t)
    (hψ : network_schrodinger_at network κ ψ t) :
    HasDerivAt (fun s => complex_field_inner (φ s) (ψ s)) 0 t := by
  have h := complex_field_inner_hasDerivAt φ ψ
    (complex_network_generator network κ (φ t))
    (complex_network_generator network κ (ψ t)) t hφ.hasDerivAt hψ.hasDerivAt
  rw [complex_network_generator_skew_adjoint, add_neg_cancel] at h
  exact h

/-- Two solutions for the same network and coupling preserve their
Hermitian inner product between any two real parameter values. -/
theorem network_schrodinger_inner_conserved
    (network : OscillatorNetwork V) (κ : ℝ) (φ ψ : ℝ → V → ℂ)
    (hφ : ∀ t, network_schrodinger_at network κ φ t)
    (hψ : ∀ t, network_schrodinger_at network κ ψ t) (s t : ℝ) :
    complex_field_inner (φ t) (ψ t) = complex_field_inner (φ s) (ψ s) := by
  have h := fun r : ℝ =>
    network_schrodinger_inner_hasDerivAt_zero network κ φ ψ r (hφ r) (hψ r)
  exact is_const_of_deriv_eq_zero
    (f := fun r => complex_field_inner (φ r) (ψ r))
    (fun r => (h r).differentiableAt) (fun r => (h r).deriv) t s

/-- Total squared magnitude is constant along a solution.
Individual vertices may exchange squared magnitude. -/
theorem network_schrodinger_normSq_conserved
    (network : OscillatorNetwork V) (κ : ℝ) (φ : ℝ → V → ℂ)
    (hφ : ∀ t, network_schrodinger_at network κ φ t) (s t : ℝ) :
    (∑ v : V, Complex.normSq (φ t v)) = ∑ v : V, Complex.normSq (φ s v) := by
  have h := network_schrodinger_inner_conserved network κ φ φ hφ hφ s t
  rw [complex_field_inner_self, complex_field_inner_self] at h
  exact Complex.ofReal_injective h

/-- The corresponding real generator trajectory conserves the sum of
q² + p² over the network between arbitrary times. -/
theorem network_generator_evolution_magnitude_sq_conserved
    (network : OscillatorNetwork V) (κ : ℝ) (X : ℝ → OscillatorConfiguration V)
    (hX : ∀ t, network_generator_evolution_at network κ X t) (s t : ℝ) :
    (∑ v : V, oscillator_magnitude_sq (X t v)) =
      ∑ v : V, oscillator_magnitude_sq (X s v) := by
  have hφ := (network_generator_evolution_iff_schrodinger network κ X).mp hX
  rw [← oscillator_configuration_complex_normSq_sum (X t),
      ← oscillator_configuration_complex_normSq_sum (X s)]
  exact network_schrodinger_normSq_conserved network κ
    (fun r => oscillator_configuration_complex_equiv V (X r)) hφ s t

/-- The difference of two solutions satisfies the same linear equation. -/
theorem network_schrodinger_at.sub
    {network : OscillatorNetwork V} {κ : ℝ} {φ ψ : ℝ → V → ℂ} {t : ℝ}
    (hφ : network_schrodinger_at network κ φ t)
    (hψ : network_schrodinger_at network κ ψ t) :
    network_schrodinger_at network κ (fun r v => φ r v - ψ r v) t := by
  intro v
  obtain ⟨a, ha, ea⟩ := hφ v
  obtain ⟨b, hb, eb⟩ := hψ v
  refine ⟨a - b, ha.sub hb, ?_⟩
  rw [mul_sub, ea, eb]
  simpa only [one_mul, neg_one_mul, sub_eq_add_neg] using!
    (complex_network_coupling_linear_combination network κ 1 (-1) (φ t) (ψ t) v).symm

/-- The total squared distance between two solutions stays constant. -/
theorem network_schrodinger_distance_sq_conserved
    (network : OscillatorNetwork V) (κ : ℝ) (φ ψ : ℝ → V → ℂ)
    (hφ : ∀ t, network_schrodinger_at network κ φ t)
    (hψ : ∀ t, network_schrodinger_at network κ ψ t) (s t : ℝ) :
    (∑ v, Complex.normSq (φ t v - ψ t v)) = ∑ v, Complex.normSq (φ s v - ψ s v) :=
  network_schrodinger_normSq_conserved network κ (fun r v => φ r v - ψ r v)
    (fun r => (hφ r).sub (hψ r)) s t

/-- Agreement of the full field at any one time determines the whole trajectory. -/
theorem network_schrodinger_unique
    (network : OscillatorNetwork V) (κ : ℝ) (φ ψ : ℝ → V → ℂ)
    (hφ : ∀ t, network_schrodinger_at network κ φ t)
    (hψ : ∀ t, network_schrodinger_at network κ ψ t)
    (s : ℝ) (hs : φ s = ψ s) : φ = ψ := by
  funext t v
  have hsum : (∑ w, Complex.normSq (φ t w - ψ t w)) = 0 := by
    simpa [hs] using network_schrodinger_distance_sq_conserved network κ φ ψ hφ hψ s t
  have hn : ∀ w ∈ (Finset.univ : Finset V), 0 ≤ Complex.normSq (φ t w - ψ t w) := by
    intro w _
    simp only [Complex.normSq_apply, ← pow_two]
    positivity
  have hv := (Finset.sum_eq_zero_iff_of_nonneg hn).mp hsum v (Finset.mem_univ v)
  exact sub_eq_zero.mp (Complex.normSq_eq_zero.mp hv)

/-- An amplitude error bound gives a squared magnitude error bound.
At a zero of the reference field the linear term vanishes. -/
theorem complex_intensity_error_le (z w : ℂ) (B : ℝ) (he : ‖z - w‖ ≤ B) :
    |‖z‖ ^ 2 - ‖w‖ ^ 2| ≤ B * (2 * ‖w‖ + B) := by
  have hd : |‖z‖ - ‖w‖| ≤ B := (abs_norm_sub_norm_le z w).trans he
  have hp : 0 ≤ ‖z‖ + ‖w‖ := add_nonneg (norm_nonneg _) (norm_nonneg _)
  rw [show ‖z‖ ^ 2 - ‖w‖ ^ 2 = (‖z‖ - ‖w‖) * (‖z‖ + ‖w‖) by ring,
    abs_mul, abs_of_nonneg hp]
  exact mul_le_mul hd (by linarith [le_abs_self (‖z‖ - ‖w‖)]) hp
    ((norm_nonneg _).trans he)

end StandingWave
