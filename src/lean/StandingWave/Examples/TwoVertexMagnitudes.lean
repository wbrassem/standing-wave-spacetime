/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Examples.TwoVertexComparison
import StandingWave.Complex.PhaseInterference

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Exact redistribution on a single edge

For the localized initial state at unit coupling only one mode rotates.
The single-step Cayley endpoint therefore lies on the continuous trajectory
at parameter arctan h. Comparing at equal parameters instead gives different
vertex magnitudes even though both total squared magnitudes are one.
-/

namespace StandingWave.TwoVertexComparison

private theorem trajectory_phase (t : ℝ) :
    trajectory t = field (Complex.exp (((-2 * t : ℝ) : ℂ) * Complex.I)) := by
  unfold trajectory
  rw [show (t : ℂ) * (-Complex.I * 2) = (((-2 * t : ℝ) : ℂ) * Complex.I) by
    push_cast
    ring]

/-- For these two modes, a single midpoint step reaches exactly the
continuous field at arctan h, including its complex phase. -/
theorem endpoint_eq_trajectory_arctan (h : ℝ) :
    endpoint h = trajectory (Real.arctan h) := by
  rw [endpoint, cayleyPhase_eq_exp, trajectory_phase]

/-- The continuous source magnitude follows the constructive branch
of the two-mode interference law. -/
theorem trajectory_source_normSq (t : ℝ) :
    Complex.normSq (trajectory t 0) = Real.cos t ^ 2 := by
  rw [trajectory_phase, field_source]
  have h := complex_interference_phase_weighted 1 (1 / 2) (1 / 2) (-2 * t)
  rw [show -2 * t = -(2 * t) by ring, Real.cos_neg, Real.cos_two_mul] at h
  rw [show -2 * t = -(2 * t) by ring]
  simp only [map_one, mul_one] at h
  push_cast at h ⊢
  convert h using 1
  · congr 1
    ring
  · ring

/-- At the target the stationary mode enters with the opposite sign. -/
theorem trajectory_target_normSq (t : ℝ) :
    Complex.normSq (trajectory t 1) = Real.sin t ^ 2 := by
  rw [trajectory_phase, field_target]
  have h := complex_interference_phase_weighted 1 (-(1 / 2)) (1 / 2) (-2 * t)
  rw [show -2 * t = -(2 * t) by ring, Real.cos_neg, Real.cos_two_mul_eq_one_sub] at h
  rw [show -2 * t = -(2 * t) by ring]
  simp only [map_one, mul_one] at h
  push_cast at h ⊢
  convert h using 1
  · congr 1
    ring
  · ring

/-- The fraction remaining at the source after one midpoint step. -/
theorem endpoint_source_normSq (h : ℝ) :
    Complex.normSq (endpoint h 0) = 1 / (1 + h ^ 2) := by
  rw [endpoint_eq_trajectory_arctan, trajectory_source_normSq,
    Real.cos_arctan, div_pow, one_pow, Real.sq_sqrt (by positivity)]

/-- The fraction reaching the target after one midpoint step. -/
theorem endpoint_target_normSq (h : ℝ) :
    Complex.normSq (endpoint h 1) = h ^ 2 / (1 + h ^ 2) := by
  rw [endpoint_eq_trajectory_arctan, trajectory_target_normSq,
    Real.sin_arctan, div_pow, Real.sq_sqrt (by positivity)]

/-- At every parameter value both fields have unit total squared magnitude. -/
theorem both_totals_one (h : ℝ) :
    (∑ v : Fin 2, Complex.normSq (trajectory h v)) = 1 ∧
    (∑ v : Fin 2, Complex.normSq (endpoint h v)) = 1 := by
  have total (t : ℝ) : (∑ v : Fin 2, Complex.normSq (trajectory t v)) = 1 := by
    rw [Fin.sum_univ_two, trajectory_source_normSq, trajectory_target_normSq]
    exact Real.cos_sq_add_sin_sq t
  rw [endpoint_eq_trajectory_arctan]
  exact ⟨total h, total (Real.arctan h)⟩

/-- At π the continuous target is dark, while one midpoint step puts
strictly more squared magnitude at that vertex. -/
theorem target_strict_gap_at_pi :
    Complex.normSq (trajectory Real.pi 1) <
      Complex.normSq (endpoint Real.pi 1) := by
  rw [trajectory_target_normSq, endpoint_target_normSq, Real.sin_pi]
  rw [zero_pow (by decide : (2 : ℕ) ≠ 0)]
  positivity

end StandingWave.TwoVertexComparison
