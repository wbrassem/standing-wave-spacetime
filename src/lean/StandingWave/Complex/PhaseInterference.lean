/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Complex.ComplexInterference

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Interference under a relative phase shift

A normalized rotation determines the interference of two scaled copies
of a common amplitude. Euler's formula then gives the dependence on a
real angle in radians. This is a local identity at a fixed parameter value.
No evolution equation or assumption about how a phase arises is needed.
-/

namespace StandingWave

/-- The original normalized rotation associated with an angle in radians. -/
noncomputable def phaseRotation (θ : ℝ) : NormalizedRotation where
  c := Real.cos θ
  s := Real.sin θ
  normalized := Real.cos_sq_add_sin_sq θ

/-- Euler's formula in the coordinate representation of a rotation. -/
theorem phaseRotation_euler (θ : ℝ) :
    (⟨(phaseRotation θ).c, (phaseRotation θ).s⟩ : ℂ) =
      Complex.exp ((θ : ℂ) * Complex.I) := by
  apply Complex.ext
  · exact (Complex.exp_ofReal_mul_I_re θ).symm
  · exact (Complex.exp_ofReal_mul_I_im θ).symm

/-- A positive angle acts as multiplication by exp(iθ) under q + ip. -/
theorem oscillator_complex_apply_phaseRotation (θ : ℝ) (x : OscillatorState) :
    oscillator_complex_equiv (apply_rotation (phaseRotation θ) x) =
      Complex.exp ((θ : ℂ) * Complex.I) * oscillator_complex_equiv x := by
  unfold apply_rotation
  rw [oscillator_complex_rotate, phaseRotation_euler]

/-- For real weights a and b, only the cosine coordinate of the relative
rotation enters the squared magnitude. This also holds for z = 0. -/
theorem complex_interference_rotation_weighted
    (z : ℂ) (a b : ℝ) (r : NormalizedRotation) :
    Complex.normSq ((a : ℂ) * z + (b : ℂ) * ((⟨r.c, r.s⟩ : ℂ) * z)) =
      (a ^ 2 + b ^ 2 + 2 * a * b * r.c) * Complex.normSq z := by
  rw [← mul_assoc, ← add_mul, map_mul]
  have h : Complex.normSq ((a : ℂ) + (b : ℂ) * (⟨r.c, r.s⟩ : ℂ)) =
      a ^ 2 + b ^ 2 + 2 * a * b * r.c := by
    simp [Complex.normSq_apply]
    linear_combination b ^ 2 * r.normalized
  rw [h]

/-- The general phase law for two real weights and a shared base amplitude. -/
theorem complex_interference_phase_weighted (z : ℂ) (a b θ : ℝ) :
    Complex.normSq ((a : ℂ) * z +
      (b : ℂ) * (Complex.exp ((θ : ℂ) * Complex.I) * z)) =
      (a ^ 2 + b ^ 2 + 2 * a * b * Real.cos θ) * Complex.normSq z := by
  rw [← phaseRotation_euler]
  exact complex_interference_rotation_weighted z a b (phaseRotation θ)

/-- Two equal contributions with arbitrary relative phase. -/
theorem complex_interference_phase (z : ℂ) (θ : ℝ) :
    Complex.normSq (z + Complex.exp ((θ : ℂ) * Complex.I) * z) =
      2 * Complex.normSq z * (1 + Real.cos θ) := by
  have h := complex_interference_phase_weighted z 1 1 θ
  simp only [Complex.ofReal_one, one_mul] at h
  rw [h]
  ring

/-- The half-angle form of the same interference law. -/
theorem complex_interference_half_angle (z : ℂ) (θ : ℝ) :
    Complex.normSq (z + Complex.exp ((θ : ℂ) * Complex.I) * z) =
      4 * Complex.normSq z * Real.cos (θ / 2) ^ 2 := by
  have h := Real.cos_two_mul (θ / 2)
  rw [show 2 * (θ / 2) = θ by ring] at h
  rw [complex_interference_phase, h]
  ring

/-- Equal, in-phase contributions give four times the squared magnitude. -/
theorem complex_interference_constructive (z : ℂ) :
    Complex.normSq (z + z) = 4 * Complex.normSq z := by
  have h := complex_interference_phase z 0
  simp only [Complex.ofReal_zero, zero_mul, Complex.exp_zero, one_mul,
    Real.cos_zero] at h
  rw [h]
  ring

/-- A half turn leaves a residual determined by the difference of the weights. -/
theorem complex_interference_half_turn_weighted (z : ℂ) (a b : ℝ) :
    Complex.normSq ((a : ℂ) * z +
      (b : ℂ) * (Complex.exp ((Real.pi : ℂ) * Complex.I) * z)) =
      (a - b) ^ 2 * Complex.normSq z := by
  rw [complex_interference_phase_weighted, Real.cos_pi]
  ring

/-- The phase law stated entirely in the original real oscillator coordinates. -/
theorem oscillator_interference_phase (x : OscillatorState) (θ : ℝ) :
    oscillator_magnitude_sq
      ⟨x.q + (apply_rotation (phaseRotation θ) x).q,
       x.p + (apply_rotation (phaseRotation θ) x).p⟩ =
      2 * oscillator_magnitude_sq x * (1 + Real.cos θ) := by
  have h := complex_interference_phase (oscillator_complex_equiv x) θ
  rw [← oscillator_complex_apply_phaseRotation, oscillator_complex_normSq] at h
  rw [← oscillator_complex_normSq]
  exact h

end StandingWave
