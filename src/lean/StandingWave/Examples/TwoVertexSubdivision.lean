/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Examples.TwoVertexMagnitudes

/-!
# Finite subdivision on a single edge

The k-th state below lies on the continuous trajectory at k arctan δ.
We check the midpoint relation for every consecutive pair. For N positive
steps of size h/N with h ≥ 0, the target squared magnitude differs from
the continuous value at h by at most h³/(3N²).
-/

namespace StandingWave.TwoVertexComparison

/--
A midpoint step can start at any relative
amplitude c.
-/
theorem field_step (δ : ℝ) (c : ℂ) :
    complex_network_midpoint network 1 δ
      (field c)
      (field (cayleyPhase δ * c)) := by
  have hs : ∀ v,
      complex_network_coupling network 1 symmetricMode v =
        ((2 : ℝ) : ℂ) * symmetricMode v := by
    simpa using symmetric_eigen
  have ha : ∀ v,
      complex_network_coupling network 1 antisymmetricMode v =
        ((0 : ℝ) : ℂ) * antisymmetricMode v := by
    simpa using antisymmetric_eigen
  have hc : cayleyPhase 0 = 1 := by
    simp [cayleyPhase]
  have hh : δ * 2 / 2 = δ := by ring
  change complex_network_midpoint network 1 δ
    (fun v => c * symmetricMode v +
      antisymmetricMode v)
    (fun v => (cayleyPhase δ * c) * symmetricMode v +
      antisymmetricMode v)
  simpa only [hh, mul_zero, zero_div, hc,
    one_mul, mul_assoc] using!
    complex_network_cayley_two_modes network 1 δ 2 0
      (fun v => c * symmetricMode v)
      antisymmetricMode
      (complex_network_eigenmode_scale
        network 1 2 symmetricMode hs c)
      ha

/-- State after k equal steps of size δ from the localized initial field. -/
noncomputable def stepState (δ : ℝ) (k : ℕ) : Fin 2 → ℂ :=
  trajectory ((k : ℝ) * Real.arctan δ)

theorem stepState_zero (δ : ℝ) : stepState δ 0 = initial := by
  simp [stepState, trajectory_zero]

/-- Consecutive states satisfy the original complex midpoint equation. -/
theorem stepState_succ (δ : ℝ) (k : ℕ) :
    complex_network_midpoint network 1 δ (stepState δ k) (stepState δ (k + 1)) := by
  have he : Complex.exp (((((k + 1 : ℕ) : ℝ) * Real.arctan δ : ℝ) : ℂ) *
      (-Complex.I * 2)) =
      cayleyPhase δ * Complex.exp ((((k : ℝ) * Real.arctan δ : ℝ) : ℂ) *
        (-Complex.I * 2)) := by
    rw [cayleyPhase_eq_exp, ← Complex.exp_add]
    congr 1
    push_cast
    ring
  unfold stepState trajectory
  rw [he]
  exact field_step δ _

/-- The elapsed continuous parameter represented by N midpoint steps. -/
noncomputable def effectiveTime (h : ℝ) (N : ℕ) : ℝ :=
  (N : ℝ) * Real.arctan (h / (N : ℝ))

/-- The exact target fraction after subdivision. -/
theorem subdivided_target_normSq (h : ℝ) (N : ℕ) :
    Complex.normSq (stepState (h / N) N 1) = Real.sin (effectiveTime h N) ^ 2 :=
  trajectory_target_normSq (effectiveTime h N)

/-- A global cubic bound for the phase lag on the nonnegative axis. -/
private theorem arctan_lag_le (x : ℝ) (hx : 0 ≤ x) :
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

/-- Accumulating the single-step lag yields a finite error estimate. -/
theorem effectiveTime_error (h : ℝ) (N : ℕ) (hh : 0 ≤ h) (hN : 0 < N) :
    |h - effectiveTime h N| ≤ h ^ 3 / (3 * (N : ℝ) ^ 2) := by
  have hn : 0 < (N : ℝ) := by exact_mod_cast hN
  have hx : 0 ≤ h / (N : ℝ) := div_nonneg hh hn.le
  have he : h - effectiveTime h N =
      (N : ℝ) * (h / N - Real.arctan (h / N)) := by
    unfold effectiveTime
    rw [mul_sub, show (N : ℝ) * (h / N) = h by field_simp]
  rw [he, abs_of_nonneg (mul_nonneg hn.le (sub_nonneg.mpr (Real.arctan_le_self hx)))]
  calc
    _ ≤ (N : ℝ) * ((h / N) ^ 3 / 3) :=
      mul_le_mul_of_nonneg_left (arctan_lag_le _ hx) hn.le
    _ = _ := by field_simp

private theorem sin_sq_error (x y : ℝ) :
    |Real.sin x ^ 2 - Real.sin y ^ 2| ≤ |x - y| := by
  have ha := Real.abs_cos_sub_cos_le (2 * y) (2 * x)
  rw [Real.cos_two_mul_eq_one_sub, Real.cos_two_mul_eq_one_sub,
    show 1 - 2 * Real.sin y ^ 2 - (1 - 2 * Real.sin x ^ 2) =
      2 * (Real.sin x ^ 2 - Real.sin y ^ 2) by ring,
    ← mul_sub 2 y x, abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2),
    abs_sub_comm y x] at ha
  linarith

/-- A finite bound on the error in the target squared magnitude. -/
theorem subdivided_target_error (h : ℝ) (N : ℕ) (hh : 0 ≤ h) (hN : 0 < N) :
    |Complex.normSq (stepState (h / N) N 1) - Complex.normSq (trajectory h 1)| ≤
      h ^ 3 / (3 * (N : ℝ) ^ 2) := by
  rw [subdivided_target_normSq, trajectory_target_normSq, abs_sub_comm]
  exact (sin_sq_error h (effectiveTime h N)).trans (effectiveTime_error h N hh hN)

/-- An explicit sufficient condition on the step count for a strict tolerance. -/
theorem subdivided_target_within (h ε : ℝ) (N : ℕ) (hh : 0 ≤ h) (hN : 0 < N)
    (henough : h ^ 3 < ε * (3 * (N : ℝ) ^ 2)) :
    |Complex.normSq (stepState (h / N) N 1) - Complex.normSq (trajectory h 1)| < ε :=
  lt_of_le_of_lt (subdivided_target_error h N hh hN)
    ((div_lt_iff₀ (by positivity : 0 < 3 * (N : ℝ) ^ 2)).mpr henough)

end StandingWave.TwoVertexComparison
