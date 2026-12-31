/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Core.ConfigurationAlgebra

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Complex coordinates for oscillator configurations

Identify the state (q, p) with q + p I at each vertex. The inverse reads
the real and imaginary parts. The choice of sign fixes the orientation
of rotations in these coordinates.

The representation preserves addition, real scaling and squared magnitude.
Only the total magnitude theorem requires finitely many vertices.
No adjacency, evolution law or probability interpretation is assumed.
-/

namespace StandingWave

section ComplexState

/-- Encode an oscillator by taking q as the real part and p as the imaginary part. -/
def oscillator_complex_equiv : OscillatorState ≃ ℂ where
  toFun x := ⟨x.q, x.p⟩
  invFun z := ⟨z.re, z.im⟩
  left_inv x := by cases x; rfl
  right_inv z := by cases z; rfl

/-- The coordinate encoding is the usual complex expression q + p I. -/
theorem oscillator_complex_eq (x : OscillatorState) :
    oscillator_complex_equiv x =
      (x.q : ℂ) + (x.p : ℂ) * Complex.I := by
  exact (Complex.re_add_im (oscillator_complex_equiv x)).symm

/-- The complex squared modulus recovers the original quadratic magnitude. -/
theorem oscillator_complex_normSq (x : OscillatorState) :
    Complex.normSq (oscillator_complex_equiv x) =
      oscillator_magnitude_sq x := by
  change Complex.normSq (⟨x.q, x.p⟩ : ℂ) = x.q ^ 2 + x.p ^ 2
  simp only [Complex.normSq_apply, pow_two]

/-- The real coordinate rotation acts by complex multiplication.
The identity holds for all coefficients, even before imposing normalization. -/
theorem oscillator_complex_rotate (x : OscillatorState) (c s : ℝ) :
    oscillator_complex_equiv (oscillator_rotate x c s) =
      (⟨c, s⟩ : ℂ) * oscillator_complex_equiv x := by
  apply Complex.ext
  · rfl
  · change s * x.q + c * x.p = c * x.p + s * x.q
    exact add_comm _ _

/-- The quarter turn (q, p) ↦ (p, −q) fixes the sign of the imaginary unit
in the complex representation of the local oscillator term. -/
theorem oscillator_complex_quarter_turn (x : OscillatorState) :
    oscillator_complex_equiv ⟨x.p, -x.q⟩ =
      (-Complex.I) * oscillator_complex_equiv x := by
  apply Complex.ext
  · rw [Complex.mul_re]
    change x.p = (-Complex.I).re * x.q - (-Complex.I).im * x.p
    simp
  · rw [Complex.mul_im]
    change -x.q = (-Complex.I).re * x.p + (-Complex.I).im * x.q
    simp

end ComplexState

section ComplexField

/-- Encode a configuration as a complex field. Both maps act vertex by vertex. -/
def oscillator_configuration_complex_equiv (V : Type*) :
    OscillatorConfiguration V ≃ (V → ℂ) where
  toFun X v := oscillator_complex_equiv (X v)
  invFun φ v := oscillator_complex_equiv.symm (φ v)
  left_inv X := by
    funext v
    exact oscillator_complex_equiv.symm_apply_apply (X v)
  right_inv φ := by
    funext v
    exact oscillator_complex_equiv.apply_symm_apply (φ v)

/-- Addition of configurations becomes pointwise addition of complex fields. -/
theorem oscillator_configuration_complex_add
    {V : Type*} (X Y : OscillatorConfiguration V) :
    oscillator_configuration_complex_equiv V (oscillator_configuration_add X Y) =
      oscillator_configuration_complex_equiv V X +
      oscillator_configuration_complex_equiv V Y := by
  funext v
  apply Complex.ext <;> rfl

/-- A real scale factor acts by the same scalar at every vertex. -/
theorem oscillator_configuration_complex_scale
    {V : Type*} (a : ℝ) (X : OscillatorConfiguration V) :
    oscillator_configuration_complex_equiv V (oscillator_configuration_scale a X) =
      fun v => (a : ℂ) * oscillator_configuration_complex_equiv V X v := by
  funext v
  apply Complex.ext
  · exact (Complex.re_ofReal_mul a (oscillator_complex_equiv (X v))).symm
  · exact (Complex.im_ofReal_mul a (oscillator_complex_equiv (X v))).symm

/-- Total squared modulus is precisely the quadratic quantity used in
the finite-network conservation theorems. -/
theorem oscillator_configuration_complex_normSq_sum
    {V : Type*} [Fintype V] (X : OscillatorConfiguration V) :
    (∑ v : V, Complex.normSq (oscillator_configuration_complex_equiv V X v)) =
      ∑ v : V, oscillator_magnitude_sq (X v) := by
  apply Finset.sum_congr rfl
  intro v _
  exact oscillator_complex_normSq (X v)

end ComplexField

end StandingWave
