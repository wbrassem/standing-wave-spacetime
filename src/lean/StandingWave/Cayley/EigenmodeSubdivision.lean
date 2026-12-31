/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Cayley.MidpointCorrespondence
import StandingWave.Complex.SchrodingerEigenmode

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Subdivision error for an arbitrary network eigenmode

For a real frequency ω, compare N actual midpoint updates of step h/N
with the explicit continuous eigenmode at time h. The estimate is global
in h and ω. It uses the rational update, with no series convergence hypothesis.
-/

namespace StandingWave

/-- Cubic phase lag for either orientation of rotation. -/
theorem abs_arctan_lag_le (x : ℝ) :
    |x - Real.arctan x| ≤ |x| ^ 3 / 3 := by
  rcases le_total 0 x with hx | hx
  · rw [abs_of_nonneg (sub_nonneg.mpr (Real.arctan_le_self hx)), abs_of_nonneg hx]
    exact arctan_lag_le x hx
  · have hn := neg_nonneg.mpr hx
    have he : x - Real.arctan x = -(-x - Real.arctan (-x)) := by
      rw [Real.arctan_neg]
      ring
    rw [he, abs_neg, abs_of_nonneg (sub_nonneg.mpr (Real.arctan_le_self hn)),
      abs_of_nonpos hx]
    exact arctan_lag_le (-x) hn

/-- Absolute error in the accumulated, unwrapped phase after N equal steps. -/
theorem cayley_subdivision_angle_error (h ω : ℝ) (N : ℕ) (hN : 0 < N) :
    |(N : ℝ) * cayleyPhaseAngle (h / N) ω - (-(h * ω))| ≤
      |h * ω| ^ 3 / (12 * (N : ℝ) ^ 2) := by
  have hn : 0 < (N : ℝ) := by exact_mod_cast hN
  let x := h * ω / (2 * (N : ℝ))
  have hx : h / (N : ℝ) * ω / 2 = x := by
    unfold x
    field_simp
  have he : (N : ℝ) * cayleyPhaseAngle (h / N) ω - (-(h * ω)) =
      (2 * (N : ℝ)) * (x - Real.arctan x) := by
    rw [cayleyPhaseAngle, hx, mul_sub,
      show 2 * (N : ℝ) * x = h * ω by unfold x; field_simp]
    ring
  have hp : 0 < 2 * (N : ℝ) := by positivity
  rw [he, abs_mul, abs_of_pos hp]
  calc
    _ ≤ (2 * (N : ℝ)) * (|x| ^ 3 / 3) :=
      mul_le_mul_of_nonneg_left (abs_arctan_lag_le x) hp.le
    _ = _ := by
      rw [show |x| = |h * ω| / (2 * (N : ℝ)) by
        unfold x
        rw [abs_div, abs_of_pos hp]]
      field_simp
      all_goals ring

/-- A chord of the unit circle is bounded by the unwrapped angular separation. -/
private theorem phase_chord_le (x y : ℝ) :
    ‖Complex.exp ((x : ℂ) * Complex.I) - Complex.exp ((y : ℂ) * Complex.I)‖ ≤
      |x - y| := by
  have he : Complex.exp ((x : ℂ) * Complex.I) - Complex.exp ((y : ℂ) * Complex.I) =
      Complex.exp ((y : ℂ) * Complex.I) *
        (Complex.exp (Complex.I * ((x - y : ℝ) : ℂ)) - 1) := by
    rw [mul_sub, mul_one, ← Complex.exp_add, Complex.ofReal_sub,
      show (y : ℂ) * Complex.I + Complex.I * ((x : ℂ) - (y : ℂ)) = (x : ℂ) * Complex.I by ring]
  rw [he, norm_mul, Complex.norm_exp_ofReal_mul_I, one_mul,
    Complex.norm_exp_I_mul_ofReal_sub_one, Real.norm_eq_abs, abs_mul,
    abs_of_pos (by norm_num : (0 : ℝ) < 2)]
  have hs : |Real.sin ((x - y) / 2)| ≤ |(x - y) / 2| :=
    Real.abs_sin_le_abs
  rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)] at hs
  linarith

/-- The scalar multiplier error has the same bound as the phase error. -/
theorem cayley_subdivision_multiplier_error (h ω : ℝ) (N : ℕ) (hN : 0 < N) :
    ‖cayleyPhase (h / N * ω / 2) ^ N -
      Complex.exp ((h : ℂ) * (-Complex.I * (ω : ℂ)))‖ ≤
      |h * ω| ^ 3 / (12 * (N : ℝ) ^ 2) := by
  have he : cayleyPhase (h / N * ω / 2) ^ N =
      Complex.exp ((((N : ℝ) * cayleyPhaseAngle (h / N) ω : ℝ) : ℂ) * Complex.I) := by
    rw [cayleyPhase_frequency_eq_exp, ← Complex.exp_nat_mul]
    unfold cayleyPhaseAngle
    congr 1
    push_cast
    ring
  have ht : (h : ℂ) * (-Complex.I * (ω : ℂ)) =
      ((-(h * ω) : ℝ) : ℂ) * Complex.I := by
    push_cast
    ring
  rw [he, ht]
  exact (phase_chord_le _ _).trans (cayley_subdivision_angle_error h ω N hN)

variable {V : Type*} [Fintype V]

/-- N equal midpoint steps covering a total parameter interval h. -/
noncomputable def midpointSubdivision (network : OscillatorNetwork V)
    (κ h : ℝ) (N : ℕ) (φ : V → ℂ) : V → ℂ :=
  (complex_network_midpoint_update network κ (h / N))^[N] φ

/-- Repeated midpoint updates of an eigenfield multiply its phase factors. -/
theorem midpoint_iterate_eigenmode (network : OscillatorNetwork V)
    (κ δ ω : ℝ) (φ : V → ℂ)
    (ha : ∀ v, complex_network_coupling network κ φ v = (ω : ℂ) * φ v)
    (n : ℕ) :
    (complex_network_midpoint_update network κ δ)^[n] φ =
      fun v => cayleyPhase (δ * ω / 2) ^ n * φ v := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Function.iterate_succ_apply', ih]
    let z := cayleyPhase (δ * ω / 2)
    have hm := complex_network_cayley_eigenmode network κ δ ω
      (fun v => z ^ n * φ v)
      (complex_network_eigenmode_scale network κ ω φ ha (z ^ n))
    have hu := (complex_network_midpoint_iff_update network κ δ _ _).mp hm
    simpa only [z, pow_succ', mul_assoc] using! hu.symm

/-- At any vertex the absolute field error decays at least as fast as N⁻²
for a fixed interval, eigenfield and real frequency. -/
theorem midpointSubdivision_eigenmode_error (network : OscillatorNetwork V)
    (κ h ω : ℝ) (φ : V → ℂ)
    (ha : ∀ v, complex_network_coupling network κ φ v = (ω : ℂ) * φ v)
    (N : ℕ) (hN : 0 < N) (v : V) :
    ‖midpointSubdivision network κ h N φ v -
      Complex.exp ((h : ℂ) * (-Complex.I * (ω : ℂ))) * φ v‖ ≤
      |h * ω| ^ 3 / (12 * (N : ℝ) ^ 2) * ‖φ v‖ := by
  rw [midpointSubdivision, midpoint_iterate_eigenmode network κ _ ω φ ha,
    ← sub_mul, norm_mul]
  exact mul_le_mul_of_nonneg_right (cayley_subdivision_multiplier_error h ω N hN)
    (norm_nonneg _)

end StandingWave
