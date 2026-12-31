/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Complex.ComplexGenerator

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Adjoint identities for complex oscillator fields

On a finite vertex set use the Hermitian pairing conjugate-linear in its
first argument. Symmetric adjacency makes the adjacency operator symmetric
for this pairing. Real coupling then gives the same identity for B = 1 + κ A.
Multiplying B by −i gives the skew-adjoint generator from ComplexGenerator.

We use the explicit finite sum on functions V → ℂ. No time parameter,
normalization of the input, or interpretation of the coupling as energy
is required.
-/

namespace StandingWave

open scoped ComplexConjugate

variable {V : Type*} [Fintype V]

/-- Pair fields by summing the conjugate of the first times the second. -/
noncomputable def complex_field_inner (φ ψ : V → ℂ) : ℂ :=
  ∑ v : V, conj (φ v) * ψ v

/-- Pairing a field with itself gives the sum of its squared moduli. -/
theorem complex_field_inner_self (φ : V → ℂ) :
    complex_field_inner φ φ = ((∑ v : V, Complex.normSq (φ v) : ℝ) : ℂ) := by
  unfold complex_field_inner
  change _ = Complex.ofRealHom (∑ v : V, Complex.normSq (φ v))
  rw [map_sum]
  apply Finset.sum_congr rfl
  intro v _
  change _ = (Complex.normSq (φ v) : ℂ)
  exact Complex.normSq_eq_conj_mul_self.symm

/-- The complex pairing of an encoded configuration with itself recovers
the total squared magnitude from the real formulation. -/
theorem complex_field_inner_configuration (X : OscillatorConfiguration V) :
    let φ := oscillator_configuration_complex_equiv V X
    complex_field_inner φ φ = ((∑ v : V, oscillator_magnitude_sq (X v) : ℝ) : ℂ) := by
  let φ := oscillator_configuration_complex_equiv V X
  exact (complex_field_inner_self φ).trans
    (congrArg (fun a : ℝ => (a : ℂ)) (oscillator_configuration_complex_normSq_sum X))

section ComplexLinearity

/-- Adjacency commutes with complex linear combinations. -/
theorem complex_network_adjacency_linear_combination
    (network : OscillatorNetwork V) (a b : ℂ) (φ ψ : V → ℂ) (v : V) :
    complex_network_adjacency network (fun w => a * φ w + b * ψ w) v =
      a * complex_network_adjacency network φ v +
      b * complex_network_adjacency network ψ v := by
  classical
  unfold complex_network_adjacency
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro w _
  by_cases h : network.adjacent v w <;> simp [h]

/-- B = 1 + κ A respects complex linear combinations for real κ. -/
theorem complex_network_coupling_linear_combination
    (network : OscillatorNetwork V) (κ : ℝ) (a b : ℂ) (φ ψ : V → ℂ) (v : V) :
    complex_network_coupling network κ (fun w => a * φ w + b * ψ w) v =
      a * complex_network_coupling network κ φ v +
      b * complex_network_coupling network κ ψ v := by
  unfold complex_network_coupling
  rw [complex_network_adjacency_linear_combination]
  ring

end ComplexLinearity

section AdjointIdentities

/-- Exchanging the two vertex indices transfers adjacency to the other
argument. A self-adjacent vertex contributes once to either side. -/
theorem complex_network_adjacency_self_adjoint
    (network : OscillatorNetwork V) (φ ψ : V → ℂ) :
    complex_field_inner φ (complex_network_adjacency network ψ) =
      complex_field_inner (complex_network_adjacency network φ) ψ := by
  classical
  unfold complex_field_inner complex_network_adjacency
  simp only [map_sum, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro w _
  apply Finset.sum_congr rfl
  intro v _
  have hsym : network.adjacent v w ↔ network.adjacent w v :=
    ⟨network.symmetric v w, network.symmetric w v⟩
  by_cases h : network.adjacent v w
  · simp [h, hsym.mp h]
  · simp [h, mt hsym.mpr h]

/-- A real coupling coefficient is unchanged by complex conjugation. -/
theorem complex_network_coupling_self_adjoint
    (network : OscillatorNetwork V) (κ : ℝ) (φ ψ : V → ℂ) :
    complex_field_inner φ (complex_network_coupling network κ ψ) =
      complex_field_inner (complex_network_coupling network κ φ) ψ := by
  have h := complex_network_adjacency_self_adjoint network φ ψ
  unfold complex_field_inner at h
  unfold complex_field_inner complex_network_coupling
  simp only [map_add, map_mul, Complex.conj_ofReal, mul_add, add_mul,
    Finset.sum_add_distrib]
  refine congrArg (fun z : ℂ => (∑ v : V, conj (φ v) * ψ v) + z) ?_
  calc
    _ = (κ : ℂ) * ∑ v : V, conj (φ v) * complex_network_adjacency network ψ v := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro v _
      ring
    _ = _ := by
      rw [h, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro v _
      ring

/-- With Φ(q,p) = q + i p, the complex generator is −i times B. -/
noncomputable def complex_network_generator
    (network : OscillatorNetwork V) (κ : ℝ) (φ : V → ℂ) (v : V) : ℂ :=
  (-Complex.I) * complex_network_coupling network κ φ v

/-- The new field operator agrees with the original real generator under Φ. -/
theorem complex_network_generator_on_configuration
    (network : OscillatorNetwork V) (κ : ℝ) (X : OscillatorConfiguration V) :
    complex_network_generator network κ (oscillator_configuration_complex_equiv V X) =
      oscillator_configuration_complex_equiv V (symmetric_network_generator network κ X) := by
  funext v
  exact (symmetric_network_generator_complex network κ X v).symm

/-- Transferring the generator across the Hermitian pairing reverses its sign. -/
theorem complex_network_generator_skew_adjoint
    (network : OscillatorNetwork V) (κ : ℝ) (φ ψ : V → ℂ) :
    complex_field_inner φ (complex_network_generator network κ ψ) =
      -complex_field_inner (complex_network_generator network κ φ) ψ := by
  have h := complex_network_coupling_self_adjoint network κ φ ψ
  unfold complex_field_inner at h
  unfold complex_field_inner complex_network_generator
  calc
    _ = (-Complex.I) * ∑ v : V, conj (φ v) * complex_network_coupling network κ ψ v := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro v _
      ring
    _ = _ := by
      rw [h, Finset.mul_sum, ← Finset.sum_neg_distrib]
      apply Finset.sum_congr rfl
      intro v _
      rw [map_mul, map_neg, Complex.conj_I]
      ring

end AdjointIdentities

end StandingWave
