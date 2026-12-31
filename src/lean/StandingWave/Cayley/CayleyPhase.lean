/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import Mathlib

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Scalar Cayley phase

This file investigates the complex multiplier associated
with midpoint evolution of a single frequency mode.

The construction is independent of network topology
and makes no assumptions about physical units.
-/

namespace StandingWave

section ScalarCayleyPhase

/--
The complex Cayley multiplier associated with
a real dimensionless phase parameter.

In a single frequency mode the parameter
will correspond to hω / 2.
-/
noncomputable def cayleyPhase (x : ℝ) : ℂ :=
  (1 - (x : ℂ) * Complex.I) /
  (1 + (x : ℂ) * Complex.I)

/--
The denominator of the scalar Cayley multiplier
is nonzero for every real parameter value.
-/
theorem cayleyPhase_denominator_ne_zero
    (x : ℝ) :
    1 + (x : ℂ) * Complex.I ≠ 0 := by
  intro h
  have hr := congrArg Complex.re h
  simp at hr

/--
The scalar Cayley multiplier has unit squared
magnitude for every real parameter value.

No smallness or convergence condition is required.
-/
theorem cayleyPhase_normSq
    (x : ℝ) :
    Complex.normSq (cayleyPhase x) = 1 := by
  unfold cayleyPhase
  rw [map_div₀]
  have h :
      Complex.normSq (1 - (x : ℂ) * Complex.I) =
      Complex.normSq (1 + (x : ℂ) * Complex.I) := by
    simp [Complex.normSq_apply]
  rw [h]
  apply div_self
  intro hz
  exact cayleyPhase_denominator_ne_zero x
    (Complex.normSq_eq_zero.mp hz)

/--
Multiplication by the scalar Cayley phase
preserves the squared magnitude of every
complex amplitude.
-/
theorem cayleyPhase_preserves_normSq
    (x : ℝ) (z : ℂ) :
    Complex.normSq (cayleyPhase x * z) =
      Complex.normSq z := by
  rw [map_mul, cayleyPhase_normSq, one_mul]

/--
Multiplication by the scalar Cayley phase is
equivalent to the corresponding implicit
midpoint relation.

The equivalence holds for every real phase
parameter and arbitrary complex amplitudes.
-/
theorem cayleyPhase_midpoint_iff
    (x : ℝ) (z w : ℂ) :
    w = cayleyPhase x * z ↔
      w - z =
        -(x : ℂ) * Complex.I * (z + w) := by
  unfold cayleyPhase
  rw [div_mul_eq_mul_div,
    eq_div_iff (cayleyPhase_denominator_ne_zero x)]
  constructor
  · intro h
    linear_combination h
  · intro h
    linear_combination h

/--
For a real frequency ω and step parameter h,
the scalar Cayley multiplier gives exactly
the implicit midpoint evolution of a complex
mode with generator −iω.

No restriction is imposed on either the
frequency or the step parameter.
-/
theorem cayleyPhase_frequency_midpoint_iff
    (h ω : ℝ) (z w : ℂ) :
    w = cayleyPhase (h * ω / 2) * z ↔
      w - z =
        (h : ℂ) * (-Complex.I * (ω : ℂ)) *
          ((z + w) / 2) := by
  rw [cayleyPhase_midpoint_iff]
  push_cast
  ring_nf

/--
The scalar Cayley multiplier admits an exact
representation as a complex phase rotation.

The rotation angle is −2 arctan x.

The identity holds for every real parameter
without a smallness or convergence condition.
-/
theorem cayleyPhase_eq_exp
    (x : ℝ) :
    cayleyPhase x =
      Complex.exp
        (((-2 * Real.arctan x : ℝ) : ℂ) *
          Complex.I) := by
  have hangle :
      (((-2 * Real.arctan x : ℝ) : ℂ) *
        Complex.I) =
      ((-Real.arctan x : ℝ) : ℂ) * Complex.I -
        (Real.arctan x : ℂ) * Complex.I := by
    push_cast
    ring
  unfold cayleyPhase
  rw [hangle, Complex.exp_sub]
  rw [div_eq_div_iff
    (cayleyPhase_denominator_ne_zero x)
    (Complex.exp_ne_zero _)]
  rw [Complex.exp_ofReal_mul_I,
      Complex.exp_ofReal_mul_I,
      Real.cos_neg,
      Real.sin_neg,
      Real.cos_arctan,
      Real.sin_arctan]
  push_cast
  ring

/--
The scalar midpoint evolution of a frequency
mode is an exact phase rotation through
−2 arctan (hω / 2).

Unlike the continuous generator phase −hω,
the Cayley phase depends nonlinearly on
the frequency and step parameter.
-/
theorem cayleyPhase_frequency_eq_exp
    (h ω : ℝ) :
    cayleyPhase (h * ω / 2) =
      Complex.exp
        (((-2 * Real.arctan (h * ω / 2) : ℝ) : ℂ) *
          Complex.I) := by
  exact cayleyPhase_eq_exp (h * ω / 2)

/--
The signed phase angle accumulated by a
single scalar Cayley evolution step.

The parameters h and ω represent the step
parameter and mode frequency respectively.
-/
noncomputable def cayleyPhaseAngle
    (h ω : ℝ) : ℝ :=
  -2 * Real.arctan (h * ω / 2)

/--
A zero step produces zero phase accumulation
for every frequency.
-/
theorem cayleyPhaseAngle_zero
    (ω : ℝ) :
    cayleyPhaseAngle 0 ω = 0 := by
  simp [cayleyPhaseAngle]

/--
The derivative of the Cayley phase angle
with respect to the step parameter.

The denominator describes the departure from
the constant phase rate of continuous evolution.
-/
theorem cayleyPhaseAngle_hasDerivAt
    (h ω : ℝ) :
    HasDerivAt
      (fun s => cayleyPhaseAngle s ω)
      (-ω / (1 + (h * ω / 2) ^ 2)) h := by
  have hd :=
    ((((hasDerivAt_id' h).mul_const ω).div_const 2).arctan).const_mul
      (-2 : ℝ)
  unfold cayleyPhaseAngle
  convert hd using 1
  ring

/--
At zero step size the Cayley phase rate agrees
exactly with the continuous generator phase rate.
-/
theorem cayleyPhaseAngle_hasDerivAt_zero
    (ω : ℝ) :
    HasDerivAt
      (fun h => cayleyPhaseAngle h ω)
      (-ω) 0 := by
  simpa using cayleyPhaseAngle_hasDerivAt 0 ω

open scoped Topology

/--
As the step parameter approaches zero through
nonzero values, the Cayley phase accumulated
per unit step approaches the continuous
generator phase rate.

This establishes first-order correspondence
for every real frequency.
-/
theorem cayleyPhaseAngle_div_tendsto
    (ω : ℝ) :
    Filter.Tendsto
      (fun h => cayleyPhaseAngle h ω / h)
      (𝓝[≠] (0 : ℝ))
      (𝓝 (-ω)) := by
  have hd := cayleyPhaseAngle_hasDerivAt_zero ω
  have hs := hd.tendsto_slope
  have heq :
      slope (fun h => cayleyPhaseAngle h ω) 0 =
        (fun h => cayleyPhaseAngle h ω / h) := by
    funext h
    simp [slope_def_field, cayleyPhaseAngle_zero]
  rw [heq] at hs
  exact hs

/--
The derivative of the scalar Cayley multiplier
at zero step size is exactly the continuous
complex generator for the corresponding
frequency mode.
-/
theorem cayleyPhase_hasDerivAt_zero
    (ω : ℝ) :
    HasDerivAt
      (fun h => cayleyPhase (h * ω / 2))
      (-Complex.I * (ω : ℂ)) 0 := by
  have hd :=
    (((cayleyPhaseAngle_hasDerivAt_zero ω).ofReal_comp).mul_const
      Complex.I).cexp
  have heq :
      (fun h => cayleyPhase (h * ω / 2)) =
      (fun h =>
        Complex.exp
          ((cayleyPhaseAngle h ω : ℂ) * Complex.I)) := by
    funext h
    exact cayleyPhase_frequency_eq_exp h ω
  rw [heq]
  simpa [cayleyPhaseAngle_zero, mul_comm] using! hd

/--
The infinitesimal Cayley evolution of an
arbitrary complex amplitude recovers the
continuous generator action exactly.
-/
theorem cayleyEvolution_hasDerivAt_zero
    (ω : ℝ) (z : ℂ) :
    HasDerivAt
      (fun h => cayleyPhase (h * ω / 2) * z)
      ((-Complex.I * (ω : ℂ)) * z) 0 := by
  exact (cayleyPhase_hasDerivAt_zero ω).mul_const z

/--
Doubling the frequency squares the Cayley multiplier exactly
when the dimensionless argument vanishes. Comparing complex
multipliers directly includes all possible full turns of phase.
-/
theorem cayleyPhase_double_eq_sq_iff (x : ℝ) :
    cayleyPhase (2 * x) = cayleyPhase x ^ 2 ↔ x = 0 := by
  constructor
  · intro he
    unfold cayleyPhase at he
    rw [div_pow, div_eq_div_iff (cayleyPhase_denominator_ne_zero (2 * x))
      (pow_ne_zero 2 (cayleyPhase_denominator_ne_zero x))] at he
    push_cast at he
    by_contra hx
    have hx' : (x : ℂ) ≠ 0 := by exact_mod_cast hx
    have hn : (4 : ℂ) * ((x : ℂ) * Complex.I) ^ 3 ≠ 0 :=
      mul_ne_zero (by norm_num) (pow_ne_zero 3 (mul_ne_zero hx' Complex.I_ne_zero))
    apply hn
    linear_combination -1 * he
  · rintro rfl
    simp [cayleyPhase]

/-- At large positive arguments the scalar Cayley phase tends to a half-turn. -/
theorem cayleyPhase_tendsto_atTop :
    Filter.Tendsto cayleyPhase Filter.atTop (𝓝 (-1 : ℂ)) := by
  let f : ℝ → ℂ := fun y => Complex.exp (((-2 * y : ℝ) : ℂ) * Complex.I)
  have hf : Continuous f := by unfold f; fun_prop
  have ht : Filter.Tendsto Real.arctan Filter.atTop (𝓝 (Real.pi / 2)) :=
    Real.tendsto_arctan_atTop.mono_right nhdsWithin_le_nhds
  have he : f (Real.pi / 2) = -1 := by
    unfold f
    rw [show -2 * (Real.pi / 2) = -Real.pi by ring, Complex.ofReal_neg,
      neg_mul, Complex.exp_neg, Complex.exp_pi_mul_I]
    norm_num
  have hl := (hf.tendsto (Real.pi / 2)).comp ht
  rw [he] at hl
  rw [show cayleyPhase = f ∘ Real.arctan from funext cayleyPhase_eq_exp]
  exact hl

/-- A global cubic bound for the phase lag on the nonnegative axis. -/
theorem arctan_lag_le (x : ℝ) (hx : 0 ≤ x) :
    x - Real.arctan x ≤ x ^ 3 / 3 := by
  let f : ℝ → ℝ := fun y => Real.arctan y - y + y ^ 3 / 3
  have hd (y : ℝ) : HasDerivAt f (y ^ 4 / (1 + y ^ 2)) y := by
    have h := ((Real.hasDerivAt_arctan y).sub (hasDerivAt_id' y)).add
      (((hasDerivAt_id' y).pow 3).div_const 3)
    have hp : 0 < 1 + y ^ 2 := by positivity
    convert h using 1
    norm_num
    field_simp
    ring
  have hm : Monotone f := by
    apply monotone_of_deriv_nonneg (fun y => (hd y).differentiableAt)
    intro y
    rw [(hd y).deriv]
    positivity
  have h := hm hx
  simp [f] at h
  linarith

end ScalarCayleyPhase

end StandingWave
