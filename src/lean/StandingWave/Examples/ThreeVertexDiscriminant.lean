/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Examples.ThreeVertexComparison

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Peak absolute intensity discriminant on the three-vertex chain

Compare the positive square roots of the discrepancies by clearing
denominators. A factorization proves strict monotonicity on each side
of the peak without differentiation. The large-step limit concerns
only this scalar diagnostic.
-/

namespace StandingWave.ChainInterference

open Filter Topology

/-- Absolute discriminant of the midpoint update from the left source. -/
noncomputable def intensityGap (h : ℝ) : ℝ :=
  |intensityDiscriminant
    (complex_network_midpoint_update exampleChain coupling h (signal 1 0))|

/-- The unique maximizing nonnegative step. -/
noncomputable def intensityPeakStep : ℝ :=
  Real.sqrt ((5 + Real.sqrt 73) / 2)

theorem intensityPeakStep_pos : 0 < intensityPeakStep := by
  unfold intensityPeakStep
  positivity

private theorem peak_data :
    5 < intensityPeakStep ^ 2 ∧
    intensityPeakStep ^ 4 = 5 * intensityPeakStep ^ 2 + 12 := by
  have hs := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 73)
  have hp : intensityPeakStep ^ 2 = (5 + Real.sqrt 73) / 2 :=
    Real.sq_sqrt (by positivity)
  rw [show intensityPeakStep ^ 4 = (intensityPeakStep ^ 2) ^ 2 by ring, hp]
  constructor
  · nlinarith [Real.sqrt_nonneg (73 : ℝ)]
  · nlinarith

private def denom (x : ℝ) := (1 + x ^ 2) * (4 + x ^ 2)

private theorem denom_pos (x : ℝ) : 0 < denom x := by
  unfold denom
  positivity

private theorem gap_sq (x : ℝ) :
    intensityGap x = (x ^ 3 / denom x) ^ 2 := by
  rw [intensityGap, midpoint_intensityDiscriminant, abs_of_nonpos
    (div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (by positivity)) (by positivity))]
  rw [neg_div, neg_neg, div_pow, denom, mul_pow, ← pow_mul]

theorem intensityGap_zero : intensityGap 0 = 0 := by
  simp [gap_sq]

theorem intensityGap_abs (x : ℝ) : intensityGap |x| = intensityGap x := by
  have hd : denom |x| = denom x := by simp [denom]
  rw [gap_sq, gap_sq, hd, ← abs_pow, div_pow, sq_abs, div_pow]

private def balance (a b : ℝ) :=
  4 * (a ^ 2 + a * b + b ^ 2) + 5 * a ^ 2 * b ^ 2 - a ^ 3 * b ^ 3

private theorem cross (a b : ℝ) :
    b ^ 3 * denom a - a ^ 3 * denom b = (b - a) * balance a b := by
  unfold denom balance
  ring

private theorem gap_lt {a b : ℝ} (ha : 0 ≤ a)
    (hc : 0 < b ^ 3 * denom a - a ^ 3 * denom b) :
    intensityGap a < intensityGap b := by
  have h := (div_lt_div_iff₀ (denom_pos a) (denom_pos b)).mpr (sub_pos.mp hc)
  have h₀ := div_nonneg (pow_nonneg ha 3) (denom_pos a).le
  rw [gap_sq, gap_sq]
  nlinarith only [mul_pos (sub_pos.mpr h) (add_pos_of_pos_of_nonneg (lt_of_le_of_lt h₀ h) h₀)]

/-- The discrepancy increases strictly from zero to the peak. -/
theorem intensityGap_increasing :
    StrictMonoOn intensityGap (Set.Icc 0 intensityPeakStep) := by
  intro a ha b hb hab
  have ha₀ : 0 ≤ a := ha.1
  have hb₀ : 0 ≤ b := hb.1
  have hbp : b ≤ intensityPeakStep := hb.2
  apply gap_lt ha₀
  rw [cross]
  apply mul_pos (sub_pos.mpr hab)
  have hq : 0 ≤ 12 + 5 * b ^ 2 - b ^ 4 := by
    have ht := mul_nonneg (sub_nonneg.mpr (pow_le_pow_left₀ hb₀ hbp 2))
      (show 0 ≤ intensityPeakStep ^ 2 + b ^ 2 - 5 by nlinarith [peak_data.1])
    nlinarith only [ht, peak_data.2]
  have hs : 3 * a ^ 2 < a ^ 2 + a * b + b ^ 2 := by
    nlinarith [mul_pos (sub_pos.mpr hab) (show 0 < 2 * a + b by linarith)]
  unfold balance
  nlinarith only [hs, mul_nonneg (sq_nonneg a) hq,
    mul_nonneg (sub_nonneg.mpr hab.le) (show 0 ≤ a ^ 2 * b ^ 3 by positivity)]

/-- The discrepancy decreases strictly after the peak. -/
theorem intensityGap_decreasing :
    StrictAntiOn intensityGap (Set.Ici intensityPeakStep) := by
  intro a ha b _ hab
  change intensityPeakStep ≤ a at ha
  have ha₀ := intensityPeakStep_pos.le.trans ha
  have hb₀ := ha₀.trans hab.le
  apply gap_lt hb₀
  rw [cross]
  apply mul_pos_of_neg_of_neg (sub_neg.mpr hab)
  have hq : 12 + 5 * a ^ 2 - a ^ 4 ≤ 0 := by
    have ht := mul_nonneg (sub_nonneg.mpr (pow_le_pow_left₀ intensityPeakStep_pos.le ha 2))
      (show 0 ≤ intensityPeakStep ^ 2 + a ^ 2 - 5 by nlinarith [peak_data.1])
    nlinarith only [ht, peak_data.2]
  have hs : b ^ 2 + b * a + a ^ 2 < 3 * b ^ 2 := by
    nlinarith [mul_pos (sub_pos.mpr hab) (show 0 < 2 * b + a by linarith)]
  unfold balance
  nlinarith only [hs, mul_nonpos_of_nonneg_of_nonpos (sq_nonneg b) hq,
    mul_nonneg (sub_nonneg.mpr hab.le) (show 0 ≤ b ^ 2 * a ^ 3 by positivity)]

/-- Both signs of the peak step attain the maximum. Every other step falls short. -/
theorem intensityGap_lt_peak (h : ℝ) (hne : |h| ≠ intensityPeakStep) :
    intensityGap h < intensityGap intensityPeakStep := by
  rw [← intensityGap_abs h]
  rcases lt_or_gt_of_ne hne with hl | hg
  · exact intensityGap_increasing ⟨abs_nonneg _, hl.le⟩
      ⟨intensityPeakStep_pos.le, le_rfl⟩ hl
  · exact intensityGap_decreasing (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr hg.le) hg

/-- An inverse-square upper bound controls the positive tail. -/
theorem intensityGap_le_inv_sq (h : ℝ) (hh : 0 < h) :
    intensityGap h ≤ (h⁻¹) ^ 2 := by
  have hd : h ^ 3 / denom h ≤ h⁻¹ := by
    rw [← one_div, div_le_div_iff₀ (denom_pos h) hh]
    unfold denom
    nlinarith [sq_nonneg h]
  rw [gap_sq]
  exact pow_le_pow_left₀ (div_nonneg (by positivity) (denom_pos h).le) hd 2

/-- The discrepancy tends to zero for large positive steps. -/
theorem intensityGap_tendsto_atTop : Tendsto intensityGap atTop (𝓝 0) := by
  have ht : Tendsto (fun h : ℝ => (h⁻¹) ^ 2) atTop (𝓝 0) := by
    simpa using (tendsto_inv_atTop_zero : Tendsto (fun h : ℝ => h⁻¹) atTop (𝓝 0)).pow 2
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ht ?_ ?_
  · exact Eventually.of_forall fun h => abs_nonneg _
  · exact (eventually_gt_atTop (0 : ℝ)).mono fun h hh => intensityGap_le_inv_sq h hh

end StandingWave.ChainInterference
