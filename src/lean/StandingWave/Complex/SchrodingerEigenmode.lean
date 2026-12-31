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
# Continuous eigenmodes of a finite oscillator network

A coupling eigenfield gives an explicit solution of the network
Schrödinger equation. A field in the adjacency kernel has frequency
one for every real coupling. Both statements are independent of any
particular graph or choice of time step.
-/

namespace StandingWave

/-- A field with coupling eigenvalue ω evolves by a common phase. -/
theorem network_schrodinger_eigenmode
    {V : Type*} [Fintype V] (network : OscillatorNetwork V) (κ : ℝ)
    (ω : ℂ) (a : V → ℂ)
    (ha : ∀ v, complex_network_coupling network κ a v = ω * a v) (t : ℝ) :
    network_schrodinger_at network κ
      (fun s v => Complex.exp ((s : ℂ) * (-Complex.I * ω)) * a v) t := by
  intro v
  have hd := (((hasDerivAt_id' t).ofReal_comp.mul_const
    (-Complex.I * ω)).cexp).mul_const (a v)
  simp only [Complex.ofReal_one, one_mul] at hd
  refine ⟨_, hd, ?_⟩
  let e := Complex.exp ((t : ℂ) * (-Complex.I * ω))
  have h := complex_network_coupling_linear_combination network κ e 0 a a v
  simp only [zero_mul, add_zero, ha v] at h
  rw [h]
  dsimp [e]
  linear_combination -(Complex.exp ((t : ℂ) * (-Complex.I * ω)) * ω * a v) *
    Complex.I_mul_I

/--
A field annihilated by the adjacency operator
evolves by a common phase rotation independently
of the network coupling strength.

The result applies to arbitrary finite symmetric
networks and arbitrary real coupling coefficients.

Every initially zero vertex remains zero along
this trajectory.
-/
theorem network_schrodinger_adjacency_kernel_mode
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (a : V → ℂ)
    (ha : ∀ v, complex_network_adjacency network a v = 0)
    (t : ℝ) :
    network_schrodinger_at network κ
      (fun s v =>
        Complex.exp ((s : ℂ) * (-Complex.I)) * a v) t := by
  have heigen :
      ∀ v, complex_network_coupling network κ a v =
        (1 : ℂ) * a v := by
    intro v
    simp [complex_network_coupling, ha v]
  simpa only [mul_one] using!
    network_schrodinger_eigenmode network κ 1 a heigen t

end StandingWave
