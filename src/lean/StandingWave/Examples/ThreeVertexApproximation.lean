/-
Copyright (c) 2027 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Examples.ThreeVertexTransfer

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Arbitrarily close transfer on the three-vertex path

At selected times the slow mode has turned an odd number of half-turns.
The fast mode misses a whole number of turns by a geometrically shrinking
phase. Conservation turns the endpoint deficit into a full-state error.
Convergence holds along the selected times, not along the entire trajectory.
-/

namespace StandingWave.ThreeVertexTransfer

open Filter StandingWave.VertexEdge
open scoped Topology

noncomputable section

/-- Squared distance to the reflected pulse, including every ordered edge. -/
def transferError (κ t : ℝ) : ℝ :=
  let x := trajectory κ t - localized 2
  magnitudeSq x.1 x.2

private theorem unit_magnitude (κ t : ℝ) :
    magnitudeSq (trajectory κ t).1 (trajectory κ t).2 = 1 := by
  let x := VertexEdge.evolution exampleChain (localized 0)
  have h := magnitudeSq_conserved exampleChain (fun s => (x s).1) (fun s => (x s).2)
    (evolution_evolvesAt exampleChain (localized 0)) 0 (κ * t)
  have hz : x 0 = localized 0 := evolution_zero exampleChain (localized 0)
  rw [hz] at h
  change magnitudeSq (x (κ * t)).1 (x (κ * t)).2 = 1
  rw [h]
  norm_num [magnitudeSq, localized, Fin.sum_univ_succ]

/-- Conservation reduces the full-state discrepancy to one observable. -/
theorem transferError_eq (κ t : ℝ) :
    transferError κ t = 2 * (1 - (trajectory κ t).1 2) := by
  have expand (x : VertexEdge.State (Fin 3)) :
      magnitudeSq (x - localized 2).1 (x - localized 2).2 =
        magnitudeSq x.1 x.2 + 1 - 2 * x.1 2 := by
    norm_num [magnitudeSq, localized, Fin.sum_univ_succ]
    ring
  change magnitudeSq (trajectory κ t - localized 2).1 (trajectory κ t - localized 2).2 = _
  rw [expand, unit_magnitude]
  ring

/-- No finite time attains zero error. -/
theorem transferError_pos (κ t : ℝ) : 0 < transferError κ t := by
  rw [transferError_eq]
  exact mul_pos (by norm_num) (sub_pos.mpr (endpoint_lt_one κ t))

/-- Pair (a,b) encodes 2a+1 slow half-turns and b fast whole turns. -/
def turns : ℕ → ℕ × ℕ
  | 0 => (0, 1)
  | n + 1 =>
    let (a, b) := turns n
    (7 * a + 4 * b + 3, 12 * a + 7 * b + 6)

/-- The signed fast phase error in units of π. -/
def residual (n : ℕ) : ℝ :=
  Real.sqrt 3 * (2 * ((turns n).1 : ℝ) + 1) - 2 * ((turns n).2 : ℝ)

theorem residual_step (n : ℕ) :
    residual (n + 1) = (7 - 4 * Real.sqrt 3) * residual n := by
  unfold residual
  rw [turns]
  generalize turns n = z
  obtain ⟨a, b⟩ := z
  dsimp only
  push_cast
  have hs := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 3)
  linear_combination (4 * (2 * (a : ℝ) + 1)) * hs

theorem residual_tendsto : Tendsto residual atTop (𝓝 0) := by
  have hs := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 3)
  have hlo : 0 ≤ 7 - 4 * Real.sqrt 3 := by
    nlinarith [sq_nonneg (Real.sqrt 3 - 7 / 4)]
  have hhi : 7 - 4 * Real.sqrt 3 < 1 := by
    by_contra! h
    have hb : 0 ≤ 3 / 2 - Real.sqrt 3 := by linarith
    nlinarith [mul_nonneg hb (Real.sqrt_nonneg 3)]
  have heq : residual = fun n : ℕ => (7 - 4 * Real.sqrt 3) ^ n * residual 0 := by
    funext n
    induction n with
    | zero => simp
    | succ n ih => rw [residual_step, ih, pow_succ]; ring
  have h := (tendsto_pow_atTop_nhds_zero_of_lt_one hlo hhi).mul_const (residual 0)
  rw [zero_mul] at h
  rw [heq]
  exact h

/-- Sample the trajectory at odd slow half-turns, starting at π, 15π, 209π in scaled time. -/
def sampleTime (κ : ℝ) (n : ℕ) : ℝ :=
  (Real.pi + ((turns n).1 : ℝ) * (2 * Real.pi)) / κ

theorem sampleTime_pos {κ : ℝ} (hκ : 0 < κ) (n : ℕ) : 0 < sampleTime κ n := by
  unfold sampleTime
  positivity

/-- The only remaining discrepancy comes from the fast phase. -/
theorem sample_error {κ : ℝ} (hκ : 0 < κ) (n : ℕ) :
    transferError κ (sampleTime κ n) = (1 - Real.cos (residual n * Real.pi)) / 3 := by
  have hphase : Real.sqrt 3 * (Real.pi + ((turns n).1 : ℝ) * (2 * Real.pi)) =
      residual n * Real.pi + ((turns n).2 : ℝ) * (2 * Real.pi) := by
    unfold residual
    ring
  rw [transferError_eq, endpoint, sampleTime, mul_comm κ, div_mul_cancel₀ _ hκ.ne',
    hphase, Real.cos_add_nat_mul_two_pi, Real.cos_add_nat_mul_two_pi, Real.cos_pi]
  ring

/-- The entire state approaches the target along the selected sequence. -/
theorem sample_error_tendsto {κ : ℝ} (hκ : 0 < κ) :
    Tendsto (fun n => transferError κ (sampleTime κ n)) atTop (𝓝 0) := by
  have hc : Continuous (fun r : ℝ => (1 - Real.cos (r * Real.pi)) / 3) := by fun_prop
  have h := (hc.tendsto 0).comp residual_tendsto
  simpa only [sample_error hκ, Function.comp_def, zero_mul, Real.cos_zero, sub_self,
    zero_div] using h

/-- Every positive tolerance is beaten at a positive time, with strictly positive error. -/
theorem arbitrarily_close {κ ε : ℝ} (hκ : 0 < κ) (hε : 0 < ε) :
    ∃ t : ℝ, 0 < t ∧ 0 < transferError κ t ∧ transferError κ t < ε := by
  have h : ∀ᶠ n in atTop, transferError κ (sampleTime κ n) < ε :=
    (sample_error_tendsto hκ).eventually (Iio_mem_nhds hε)
  obtain ⟨n, hn⟩ := h.exists
  exact ⟨sampleTime κ n, sampleTime_pos hκ n, transferError_pos _ _, hn⟩

end

end StandingWave.ThreeVertexTransfer
