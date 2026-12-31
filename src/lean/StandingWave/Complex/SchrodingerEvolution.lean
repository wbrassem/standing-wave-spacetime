/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Complex.ComplexInterference
import StandingWave.Complex.SchrodingerEigenmode
import StandingWave.Complex.NetworkSpectrum

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Global solutions of the finite network equation

Spectral decomposition supplies existence. Conservation of the squared
distance gives uniqueness independently of the choice of eigenbasis.
The real oscillator equation inherits both conclusions.
-/

namespace StandingWave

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

/-- Continuous evolution obtained by rotating every weighted eigenmode. -/
noncomputable def networkSpectralTrajectory (network : OscillatorNetwork V)
    (κ : ℝ) (x : V → ℂ) : ℝ → V → ℂ :=
  modeTrajectory Finset.univ (networkFrequency network κ) (networkMode network κ x)

/-- At time zero the spectral trajectory recovers its prescribed initial field. -/
theorem networkSpectralTrajectory_zero (network : OscillatorNetwork V)
    (κ : ℝ) (x : V → ℂ) : networkSpectralTrajectory network κ x 0 = x := by
  rw [networkSpectralTrajectory, modeTrajectory_zero, networkMode_sum]

/-- Existence of a trajectory satisfying the network equation at every real time. -/
theorem networkSpectralTrajectory_solves (network : OscillatorNetwork V)
    (κ : ℝ) (x : V → ℂ) (t : ℝ) :
    network_schrodinger_at network κ (networkSpectralTrajectory network κ x) t :=
  modeTrajectory_solves network κ Finset.univ (networkFrequency network κ)
    (networkMode network κ x) (fun j _ => networkMode_eigen network κ x j) t

/-- Every solution with the given initial field equals the spectral trajectory. -/
theorem network_schrodinger_eq_spectral (network : OscillatorNetwork V) (κ : ℝ)
    (x : V → ℂ) (ψ : ℝ → V → ℂ) (h0 : ψ 0 = x)
    (hs : ∀ t, network_schrodinger_at network κ ψ t) :
    ψ = networkSpectralTrajectory network κ x :=
  network_schrodinger_unique network κ ψ (networkSpectralTrajectory network κ x)
    hs (networkSpectralTrajectory_solves network κ x) 0
    (h0.trans (networkSpectralTrajectory_zero network κ x).symm)

/-- Every complex initial field determines exactly one global solution. -/
theorem network_schrodinger_existsUnique (network : OscillatorNetwork V)
    (κ : ℝ) (x : V → ℂ) :
    ∃! ψ : ℝ → V → ℂ, ψ 0 = x ∧ ∀ t, network_schrodinger_at network κ ψ t := by
  refine ⟨networkSpectralTrajectory network κ x,
    ⟨networkSpectralTrajectory_zero network κ x,
      networkSpectralTrajectory_solves network κ x⟩, ?_⟩
  intro ψ hψ
  exact network_schrodinger_eq_spectral network κ x ψ hψ.1 hψ.2

/-- The original real oscillator system has exactly one global solution
for each prescribed initial configuration. -/
theorem network_generator_evolution_existsUnique (network : OscillatorNetwork V)
    (κ : ℝ) (X : OscillatorConfiguration V) :
    ∃! Y : ℝ → OscillatorConfiguration V, Y 0 = X ∧
      ∀ t, network_generator_evolution_at network κ Y t := by
  let e := oscillator_configuration_complex_equiv V
  obtain ⟨φ, ⟨h0, hs⟩, hu⟩ := network_schrodinger_existsUnique network κ (e X)
  let Y := fun t => e.symm (φ t)
  have he : (fun t => e (Y t)) = φ := funext fun t => e.apply_symm_apply (φ t)
  refine ⟨Y, ⟨?_, ?_⟩, ?_⟩
  · exact e.injective ((congrFun he 0).trans h0)
  · apply (network_generator_evolution_iff_schrodinger network κ Y).mpr
    change ∀ t, network_schrodinger_at network κ (fun r => e (Y r)) t
    rw [he]
    exact hs
  · intro Z hZ
    have hz := hu (fun t => e (Z t)) ⟨congrArg e hZ.1,
      (network_generator_evolution_iff_schrodinger network κ Z).mp hZ.2⟩
    funext t
    exact e.injective (congrFun (hz.trans he.symm) t)

end StandingWave
