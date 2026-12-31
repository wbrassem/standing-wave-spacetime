/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Complex.ComplexAdjoint
import StandingWave.Cayley.CayleyPhase

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Cayley evolution of network eigenmodes

A complex eigenmode of the network coupling
operator evolves under the midpoint equation
by multiplication by a scalar Cayley phase.

This construction connects the scalar phase
analysis with the finite oscillator network.
-/

namespace StandingWave

variable {V : Type*} [Fintype V]

section CayleyEigenmode

/--
The complex midpoint evolution relation on
a finite oscillator network.

The generator acts on the arithmetic midpoint
of the initial and final complex fields.
-/
def complex_network_midpoint
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (φ ψ : V → ℂ) : Prop :=
  ∀ v : V,
    ψ v - φ v =
      (h : ℂ) *
        complex_network_generator network κ
          (fun w => (φ w + ψ w) / 2) v

/--
Multiplication of a network eigenmode by
an arbitrary complex scalar preserves its
eigenvalue equation.
-/
theorem complex_network_eigenmode_scale
    (network : OscillatorNetwork V)
    (κ ω : ℝ)
    (φ : V → ℂ)
    (ha : ∀ v,
      complex_network_coupling network κ φ v =
        (ω : ℂ) * φ v)
    (c : ℂ) (v : V) :
    complex_network_coupling network κ
        (fun w => c * φ w) v =
      (ω : ℂ) * (c * φ v) := by
  have hc :=
    complex_network_coupling_linear_combination
      network κ c 0 φ φ v
  simp only [zero_mul, add_zero, ha v] at hc
  rw [hc]
  ring

/--
The midpoint of an eigenmode and any complex
scalar multiple of that eigenmode satisfies
the same eigenvalue equation.
-/
theorem complex_network_eigenmode_midpoint
    (network : OscillatorNetwork V)
    (κ ω : ℝ)
    (φ : V → ℂ)
    (ha : ∀ v,
      complex_network_coupling network κ φ v =
        (ω : ℂ) * φ v)
    (c : ℂ) (v : V) :
    complex_network_coupling network κ
        (fun w => (φ w + c * φ w) / 2) v =
      (ω : ℂ) * ((φ v + c * φ v) / 2) := by
  have heq :
      (fun w => (φ w + c * φ w) / 2) =
      (fun w => ((1 + c) / 2) * φ w) := by
    funext w
    ring
  rw [heq]
  rw [complex_network_eigenmode_scale
    network κ ω φ ha]
  ring

/--
Every network eigenmode admits an exact
midpoint evolution given by multiplication
by the corresponding scalar Cayley phase.

The result holds for arbitrary real coupling,
frequency and step parameters.

No series convergence assumption is required.
-/
theorem complex_network_cayley_eigenmode
    (network : OscillatorNetwork V)
    (κ h ω : ℝ)
    (φ : V → ℂ)
    (ha : ∀ v,
      complex_network_coupling network κ φ v =
        (ω : ℂ) * φ v) :
    complex_network_midpoint network κ h φ
      (fun v => cayleyPhase (h * ω / 2) * φ v) := by
  intro v
  unfold complex_network_generator
  rw [complex_network_eigenmode_midpoint
    network κ ω φ ha]
  have hs :=
    (cayleyPhase_frequency_midpoint_iff
      h ω (φ v)
      (cayleyPhase (h * ω / 2) * φ v)).mp rfl
  linear_combination hs

end CayleyEigenmode

section CayleySuperposition

/--
The complex network generator respects
pointwise addition of complex fields.
-/
theorem complex_network_generator_add
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (φ ψ : V → ℂ)
    (v : V) :
    complex_network_generator network κ
        (fun w => φ w + ψ w) v =
      complex_network_generator network κ φ v +
      complex_network_generator network κ ψ v := by
  have ha :=
    complex_network_coupling_linear_combination
      network κ 1 1 φ ψ v
  simp only [one_mul] at ha
  unfold complex_network_generator
  rw [ha]
  ring

/--
Two solutions of the same complex midpoint
equation may be superimposed.

The sum of their final fields satisfies the
midpoint equation for the sum of their
initial fields.
-/
theorem complex_network_midpoint_add
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (φ₁ φ₂ ψ₁ ψ₂ : V → ℂ)
    (h₁ : complex_network_midpoint
      network κ h φ₁ ψ₁)
    (h₂ : complex_network_midpoint
      network κ h φ₂ ψ₂) :
    complex_network_midpoint network κ h
      (fun v => φ₁ v + φ₂ v)
      (fun v => ψ₁ v + ψ₂ v) := by
  intro v
  have heq :
      (fun w =>
        (φ₁ w + φ₂ w + (ψ₁ w + ψ₂ w)) / 2) =
      (fun w =>
        (φ₁ w + ψ₁ w) / 2 +
        (φ₂ w + ψ₂ w) / 2) := by
    funext w
    ring
  rw [heq]
  rw [complex_network_generator_add]
  linear_combination h₁ v + h₂ v

/--
A superposition of two network eigenmodes
admits an exact midpoint evolution obtained
by applying the corresponding scalar Cayley
phase independently to each mode.

The two frequencies may differ.

No orthogonality, normalization or series
convergence assumption is required.
-/
theorem complex_network_cayley_two_modes
    (network : OscillatorNetwork V)
    (κ h ω₁ ω₂ : ℝ)
    (φ₁ φ₂ : V → ℂ)
    (ha₁ : ∀ v,
      complex_network_coupling network κ φ₁ v =
        (ω₁ : ℂ) * φ₁ v)
    (ha₂ : ∀ v,
      complex_network_coupling network κ φ₂ v =
        (ω₂ : ℂ) * φ₂ v) :
    complex_network_midpoint network κ h
      (fun v => φ₁ v + φ₂ v)
      (fun v =>
        cayleyPhase (h * ω₁ / 2) * φ₁ v +
        cayleyPhase (h * ω₂ / 2) * φ₂ v) := by
  exact complex_network_midpoint_add
    network κ h φ₁ φ₂
    (fun v => cayleyPhase (h * ω₁ / 2) * φ₁ v)
    (fun v => cayleyPhase (h * ω₂ / 2) * φ₂ v)
    (complex_network_cayley_eigenmode
      network κ h ω₁ φ₁ ha₁)
    (complex_network_cayley_eigenmode
      network κ h ω₂ φ₂ ha₂)

end CayleySuperposition

end StandingWave
