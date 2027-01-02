/-
Copyright (c) 2027 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Wave.Dispersion

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Phase and group velocities on the periodic chain

Use a signed angle per edge and the continuous dispersion curves sampled
by the finite ring. Velocities are in edges per unit of model time.
The phase quotient is interpreted only away from zero. The group velocity
is a derivative of the curve, not a bound on the support of a solution.
-/

namespace StandingWave.PeriodicChain

open scoped Topology
open Filter

/-- Signed phase velocity at a nonzero spatial angle. -/
noncomputable def phaseVelocity (ω : ℝ → ℝ) (θ : ℝ) : ℝ := ω θ / θ

/-- Group velocity where the dispersion curve is differentiable. -/
noncomputable def groupVelocity (ω : ℝ → ℝ) (θ : ℝ) : ℝ := deriv ω θ

/-- The tuned oscillator has a smooth dispersion curve on the entire line. -/
theorem tunedFrequency_hasDerivAt (θ : ℝ) :
    HasDerivAt tunedFrequency (Real.sin θ) θ := by
  unfold tunedFrequency
  simpa only [neg_neg] using! (Real.hasDerivAt_cos θ).const_sub (1 : ℝ)

/-- The tuned group velocity changes sign under reversal of direction. -/
theorem tuned_groupVelocity (θ : ℝ) :
    groupVelocity tunedFrequency θ = Real.sin θ :=
  (tunedFrequency_hasDerivAt θ).deriv

/-- A uniform bound on the slope of the tuned dispersion curve. -/
theorem tuned_groupVelocity_bound (θ : ℝ) :
    |groupVelocity tunedFrequency θ| ≤ 1 := by
  rw [tuned_groupVelocity]
  apply Real.abs_sin_le_one

/-- The bound is sharp at a quarter turn. -/
theorem tuned_groupVelocity_peak :
    groupVelocity tunedFrequency (Real.pi / 2) = 1 := by
  rw [tuned_groupVelocity, Real.sin_pi_div_two]

/-- The phase velocity vanishes in the long-wave limit. -/
theorem tuned_phaseVelocity_tendsto :
    Tendsto (phaseVelocity tunedFrequency) (𝓝[≠] 0) (𝓝 0) := by
  have hs := (tunedFrequency_hasDerivAt 0).tendsto_slope
  have he : slope tunedFrequency 0 = phaseVelocity tunedFrequency := by
    funext θ
    simp [slope_def_field, phaseVelocity, tunedFrequency]
  rwa [he, Real.sin_zero] at hs

/-- The tuned group velocity also tends to zero. -/
theorem tuned_groupVelocity_tendsto :
    Tendsto (groupVelocity tunedFrequency) (𝓝 0) (𝓝 0) := by
  rw [show groupVelocity tunedFrequency = Real.sin from funext tuned_groupVelocity]
  simpa using (Real.continuous_sin.tendsto (0 : ℝ))

/-- Derivative of the signed sine branch before taking an absolute value. -/
private theorem signedWave_hasDerivAt (θ : ℝ) :
    HasDerivAt (fun x : ℝ => 2 * Real.sin (x / 2)) (Real.cos (θ / 2)) θ := by
  have hd := (((hasDerivAt_id' θ).div_const 2).sin).const_mul (2 : ℝ)
  convert hd using 1
  ring

/-- Positive angles up to the next zero of the sine branch. -/
theorem wave_groupVelocity_pos_angle {θ : ℝ} (h : 0 < θ) (hu : θ < 2 * Real.pi) :
    groupVelocity waveFrequency θ = Real.cos (θ / 2) := by
  have he : waveFrequency =ᶠ[𝓝 θ] (fun x : ℝ => 2 * Real.sin (x / 2)) := by
    filter_upwards [Ioi_mem_nhds h, Iio_mem_nhds hu] with x hx hxu
    change 0 < x at hx
    change x < 2 * Real.pi at hxu
    rw [waveFrequency, abs_of_pos (Real.sin_pos_of_pos_of_lt_pi
      (by linarith : 0 < x / 2) (by linarith))]
  exact ((signedWave_hasDerivAt θ).congr_of_eventuallyEq he).deriv

/-- On the negative side the absolute value reverses the slope. -/
theorem wave_groupVelocity_neg_angle {θ : ℝ} (hl : -(2 * Real.pi) < θ) (h : θ < 0) :
    groupVelocity waveFrequency θ = -Real.cos (θ / 2) := by
  have he : waveFrequency =ᶠ[𝓝 θ] (fun x : ℝ => -(2 * Real.sin (x / 2))) := by
    filter_upwards [Ioi_mem_nhds hl, Iio_mem_nhds h] with x hxl hx
    change -(2 * Real.pi) < x at hxl
    change x < 0 at hx
    have hs := Real.sin_pos_of_pos_of_lt_pi (by linarith : 0 < -(x / 2)) (by linarith)
    rw [Real.sin_neg] at hs
    rw [waveFrequency, abs_of_neg (neg_pos.mp hs), mul_neg]
  exact ((signedWave_hasDerivAt θ).neg.congr_of_eventuallyEq he).deriv

/-- The right-hand phase velocity tends to one in normalized units. -/
theorem wave_phaseVelocity_tendsto_right :
    Tendsto (phaseVelocity waveFrequency) (𝓝[>] 0) (𝓝 1) := by
  have hsub : 𝓝[>] (0 : ℝ) ≤ 𝓝[≠] 0 :=
    nhdsWithin_mono _ (fun _ hx => ne_of_gt (Set.mem_Ioi.mp hx))
  apply (waveFrequency_div_abs_tendsto.mono_left hsub).congr'
  filter_upwards [self_mem_nhdsWithin] with x hx
  rw [phaseVelocity, abs_of_pos (Set.mem_Ioi.mp hx)]

/-- The right-hand limiting slope is one. No derivative at the cusp is used. -/
theorem wave_groupVelocity_tendsto_right :
    Tendsto (groupVelocity waveFrequency) (𝓝[>] 0) (𝓝 1) := by
  have hc : Continuous (fun x : ℝ => Real.cos (x / 2)) := by fun_prop
  have ht : Tendsto (fun x : ℝ => Real.cos (x / 2)) (𝓝[>] 0) (𝓝 1) := by
    have ht₀ : Tendsto (fun x : ℝ => Real.cos (x / 2)) (𝓝 0) (𝓝 1) := by
      simpa using hc.tendsto 0
    exact ht₀.mono_left nhdsWithin_le_nhds
  apply ht.congr'
  filter_upwards [self_mem_nhdsWithin,
    mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds (by positivity : (0 : ℝ) < 2 * Real.pi))]
    with x hx hu
  exact (wave_groupVelocity_pos_angle hx hu).symm

/-- The opposite direction has the opposite limiting group velocity. -/
theorem wave_groupVelocity_tendsto_left :
    Tendsto (groupVelocity waveFrequency) (𝓝[<] 0) (𝓝 (-1)) := by
  have hc : Continuous (fun x : ℝ => -Real.cos (x / 2)) := by fun_prop
  have ht : Tendsto (fun x : ℝ => -Real.cos (x / 2)) (𝓝 0) (𝓝 (-1)) := by
    simpa using hc.tendsto 0
  apply (ht.mono_left (show 𝓝[<] (0 : ℝ) ≤ 𝓝 0 from nhdsWithin_le_nhds)).congr'
  filter_upwards [self_mem_nhdsWithin,
    mem_nhdsWithin_of_mem_nhds (Ioi_mem_nhds (neg_neg_of_pos
      (by positivity : (0 : ℝ) < 2 * Real.pi)))] with x hx hl
  exact (wave_groupVelocity_neg_angle hl hx).symm

end StandingWave.PeriodicChain
