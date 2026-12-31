/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Complex.ComplexRepresentation
import StandingWave.Generator.NetworkGenerator

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# The simultaneous generator in complex coordinates

Let Φ encode each oscillator as q + i p and A sum a complex field over
adjacent vertices. The real generator G obeys Φ(G X) = −i (1 + κ A) Φ(X).
The quarter turn comes from the coordinate convention chosen for Φ.

These identities concern a single application of G. They assume neither
a time derivative nor a discrete update rule.
-/

namespace StandingWave

/-- Sum the complex amplitudes at neighbors of v, counting each once. -/
noncomputable def complex_network_adjacency
    {V : Type*} [Fintype V] (network : OscillatorNetwork V)
    (φ : V → ℂ) (v : V) : ℂ := by
  classical
  exact ∑ w : V, if network.adjacent v w then φ w else 0

/-- The field operator B = 1 + κ A, before the quarter turn. -/
noncomputable def complex_network_coupling
    {V : Type*} [Fintype V] (network : OscillatorNetwork V)
    (κ : ℝ) (φ : V → ℂ) (v : V) : ℂ :=
  φ v + (κ : ℂ) * complex_network_adjacency network φ v

/-- Real and imaginary parts of a finite sum can be accumulated separately. -/
private theorem complex_sum_coordinates
    {V : Type*} (S : Finset V) (f : V → ℂ) :
    (∑ w ∈ S, f w).re = (∑ w ∈ S, (f w).re) ∧
    (∑ w ∈ S, f w).im = ∑ w ∈ S, (f w).im := by
  classical
  induction S using Finset.induction_on with
  | empty => simp
  | @insert w S hw ih =>
      simp only [Finset.sum_insert hw, Complex.add_re, Complex.add_im]
      exact ⟨congrArg (fun t => (f w).re + t) ih.1,
        congrArg (fun t => (f w).im + t) ih.2⟩

open scoped Classical in
/-- Complex adjacency acts separately on the two real coordinate fields. -/
theorem complex_network_adjacency_coordinates
    {V : Type*} [Fintype V] (network : OscillatorNetwork V)
    (φ : V → ℂ) (v : V) :
    (complex_network_adjacency network φ v).re =
      (∑ w : V, if network.adjacent v w then (φ w).re else 0) ∧
    (complex_network_adjacency network φ v).im =
      (∑ w : V, if network.adjacent v w then (φ w).im else 0) := by
  simpa only [complex_network_adjacency, Finset.sum_filter] using
    (complex_sum_coordinates
      (Finset.univ.filter (fun w : V => network.adjacent v w)) φ)

/-- Encoding the real generator output gives the coupled complex field
multiplied by −i at each vertex, for every real coupling coefficient. -/
theorem symmetric_network_generator_complex
    {V : Type*} [Fintype V] (network : OscillatorNetwork V)
    (κ : ℝ) (X : OscillatorConfiguration V) (v : V) :
    oscillator_configuration_complex_equiv V
        (symmetric_network_generator network κ X) v =
      (-Complex.I) * complex_network_coupling network κ
        (oscillator_configuration_complex_equiv V X) v := by
  classical
  let φ := oscillator_configuration_complex_equiv V X
  let z := complex_network_coupling network κ φ v
  obtain ⟨hr, hi⟩ := complex_network_adjacency_coordinates network φ v
  have hg : symmetric_network_generator network κ X v =
      (⟨z.im, -z.re⟩ : OscillatorState) := by
    have him : z.im = (φ v).im + κ *
        (∑ w : V, if network.adjacent v w then (φ w).im else 0) := by
      simp only [z, complex_network_coupling, Complex.add_im, Complex.im_ofReal_mul, hi]
    have hre : z.re = (φ v).re + κ *
        (∑ w : V, if network.adjacent v w then (φ w).re else 0) := by
      simp only [z, complex_network_coupling, Complex.add_re, Complex.re_ofReal_mul, hr]
    exact (congrArg₂ (fun a b : ℝ => (⟨a, -b⟩ : OscillatorState)) him hre).symm
  change oscillator_complex_equiv (symmetric_network_generator network κ X v) =
    (-Complex.I) * z
  rw [hg]
  exact oscillator_complex_quarter_turn ⟨z.re, z.im⟩

/-- Multiplication by i recovers the coupled field in the chosen convention. -/
theorem I_mul_symmetric_network_generator_complex
    {V : Type*} [Fintype V] (network : OscillatorNetwork V)
    (κ : ℝ) (X : OscillatorConfiguration V) (v : V) :
    Complex.I * oscillator_configuration_complex_equiv V
        (symmetric_network_generator network κ X) v =
      complex_network_coupling network κ
        (oscillator_configuration_complex_equiv V X) v := by
  rw [symmetric_network_generator_complex, ← mul_assoc, mul_neg,
    Complex.I_mul_I, neg_neg, one_mul]

end StandingWave
