/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Cayley.MidpointEvolution
import StandingWave.Cayley.CayleyEigenmode

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Real and complex midpoint evolution

Encoding a configuration by q + ip preserves its arithmetic midpoint.
Consequently the complex midpoint equation characterizes the image of the
unique real update. The result holds for every real step and coupling.
-/

namespace StandingWave

variable {V : Type*}

/-- Encoding the midpoint agrees with taking the midpoint after encoding. -/
theorem oscillator_configuration_complex_midpoint (X Y : OscillatorConfiguration V) :
    oscillator_configuration_complex_equiv V (oscillator_configuration_midpoint X Y) =
      fun v => (oscillator_configuration_complex_equiv V X v +
        oscillator_configuration_complex_equiv V Y v) / 2 := by
  funext v
  apply (eq_div_iff (by norm_num : (2 : ℂ) ≠ 0)).mpr
  rw [mul_two]
  apply Complex.ext
  · change ((X v).q + (Y v).q) / 2 + ((X v).q + (Y v).q) / 2 =
      (X v).q + (Y v).q
    ring
  · change ((X v).p + (Y v).p) / 2 + ((X v).p + (Y v).p) / 2 =
      (X v).p + (Y v).p
    ring

variable [Fintype V]

/-- The complex midpoint equation is equivalent to the original pair
of real coordinate equations at every vertex. -/
theorem complex_network_midpoint_iff_real
    (network : OscillatorNetwork V) (κ h : ℝ) (X Y : OscillatorConfiguration V) :
    complex_network_midpoint network κ h
      (oscillator_configuration_complex_equiv V X)
      (oscillator_configuration_complex_equiv V Y) ↔
    ∀ v : V,
      (Y v).q - (X v).q = h * (symmetric_network_generator network κ
        (oscillator_configuration_midpoint X Y) v).q ∧
      (Y v).p - (X v).p = h * (symmetric_network_generator network κ
        (oscillator_configuration_midpoint X Y) v).p := by
  unfold complex_network_midpoint
  apply forall_congr'
  intro v
  rw [← oscillator_configuration_complex_midpoint X Y,
    complex_network_generator_on_configuration]
  constructor
  · intro he
    constructor
    · have hr := congrArg Complex.re he
      rw [Complex.sub_re, Complex.re_ofReal_mul] at hr
      exact hr
    · have hi := congrArg Complex.im he
      rw [Complex.sub_im, Complex.im_ofReal_mul] at hi
      exact hi
  · rintro ⟨hq, hp⟩
    apply Complex.ext
    · rw [Complex.sub_re, Complex.re_ofReal_mul]
      exact hq
    · rw [Complex.sub_im, Complex.im_ofReal_mul]
      exact hp

/-- Transport the Phase I update to complex fields using the coordinate bijection. -/
noncomputable def complex_network_midpoint_update
    (network : OscillatorNetwork V) (κ h : ℝ) (φ : V → ℂ) : V → ℂ :=
  oscillator_configuration_complex_equiv V
    (symmetric_network_midpoint_update network κ h
      ((oscillator_configuration_complex_equiv V).symm φ))

/-- The midpoint relation holds exactly for the transported endpoint. -/
theorem complex_network_midpoint_iff_update
    (network : OscillatorNetwork V) (κ h : ℝ) (φ ψ : V → ℂ) :
    complex_network_midpoint network κ h φ ψ ↔
      ψ = complex_network_midpoint_update network κ h φ := by
  obtain ⟨X, rfl⟩ := (oscillator_configuration_complex_equiv V).surjective φ
  obtain ⟨Y, rfl⟩ := (oscillator_configuration_complex_equiv V).surjective ψ
  unfold complex_network_midpoint_update
  rw [Equiv.symm_apply_apply, (oscillator_configuration_complex_equiv V).injective.eq_iff,
    complex_network_midpoint_iff_real]
  constructor
  · intro hstep
    exact symmetric_network_midpoint_unique network κ h X Y _ hstep
      (symmetric_network_midpoint_update_satisfies network κ h X)
  · intro he
    subst Y
    exact symmetric_network_midpoint_update_satisfies network κ h X

/-- Every complex input has exactly one midpoint endpoint. -/
theorem complex_network_midpoint_existsUnique
    (network : OscillatorNetwork V) (κ h : ℝ) (φ : V → ℂ) :
    ∃! ψ, complex_network_midpoint network κ h φ ψ := by
  refine ⟨complex_network_midpoint_update network κ h φ, ?_, ?_⟩
  · exact (complex_network_midpoint_iff_update network κ h φ _).mpr rfl
  · intro ψ hψ
    exact (complex_network_midpoint_iff_update network κ h φ ψ).mp hψ

/-- Every complex midpoint solution preserves total squared magnitude. -/
theorem complex_network_midpoint_conserves
    (network : OscillatorNetwork V) (κ h : ℝ) (φ ψ : V → ℂ)
    (hstep : complex_network_midpoint network κ h φ ψ) :
    (∑ v, Complex.normSq (ψ v)) = ∑ v, Complex.normSq (φ v) := by
  rw [(complex_network_midpoint_iff_update network κ h φ ψ).mp hstep]
  obtain ⟨X, rfl⟩ := (oscillator_configuration_complex_equiv V).surjective φ
  unfold complex_network_midpoint_update
  rw [Equiv.symm_apply_apply, oscillator_configuration_complex_normSq_sum,
    oscillator_configuration_complex_normSq_sum]
  exact symmetric_network_midpoint_update_conserves network κ h X

end StandingWave
