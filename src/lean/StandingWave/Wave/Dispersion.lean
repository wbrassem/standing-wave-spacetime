/-
Copyright (c) 2027 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Wave.FourierModes
import StandingWave.Wave.WaveCriterion

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Dispersion on a periodic chain

The real part of a Fourier mode tests the same real Laplacian as the
second-order wave criterion. The angle functions below extend the allowed
angles to real arguments. Their limits concern long wavelengths in units
of the edge spacing. A fixed finite ring has only finitely many modes.
-/

namespace StandingWave.PeriodicChain

variable {N : ℕ}

/-- Eigenvalue of L = 2I − A at spatial angle θ. -/
noncomputable def laplacianSymbol (θ : ℝ) : ℝ :=
  2 - 2 * Real.cos θ

/-- Nonnegative frequency of the graph wave equation with coefficient one. -/
noncomputable def waveFrequency (θ : ℝ) : ℝ :=
  2 * |Real.sin (θ / 2)|

/-- Signed frequency of the original oscillator at coupling −1/2. -/
noncomputable def tunedFrequency (θ : ℝ) : ℝ :=
  1 - Real.cos θ

/-- The uniform field forces the coupling if all accelerations agree. -/
theorem waveAgreement_tuning (hN : 3 ≤ N) {κ b : ℝ}
    (ha : networkWaveAgreement (network N) κ b) : κ = -(1 / 2) := by
  let v : Fin N := ⟨0, by omega⟩
  have ht := ha.tuning v
  rw [degree_two hN] at ht
  norm_num at ht
  linarith

/-- The real part of each Fourier mode is a real Laplacian eigenfield. -/
theorem fourierMode_re_laplacian (hN : 3 ≤ N) (k v : Fin N) :
    networkLaplacian (network N) (fun w => (fourierMode k w).re) v =
      laplacianSymbol (modeAngle k) * (fourierMode k v).re := by
  have ha := fourierMode_adjacency hN k v
  rw [complex_neighbor_sum hN, two_mul, add_mul] at ha
  have hr := congrArg Complex.re ha
  simp only [Complex.add_re, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im,
    zero_mul, sub_zero] at hr
  rw [networkLaplacian, degree_two hN, neighbor_sum hN, laplacianSymbol]
  push_cast
  linarith only [hr]

/-- The wave frequency squared is precisely the Laplacian eigenvalue. -/
theorem waveFrequency_sq (θ : ℝ) :
    waveFrequency θ ^ 2 = laplacianSymbol θ := by
  have hc := Real.cos_two_mul_eq_one_sub (θ / 2)
  rw [show 2 * (θ / 2) = θ by ring] at hc
  rw [waveFrequency, mul_pow, sq_abs, laplacianSymbol, hc]
  ring

/-- Specialize the P09b frequency without imposing a time discretization. -/
theorem modeFrequency_tuned (k : Fin N) :
    modeFrequency (-(1 / 2)) k = tunedFrequency (modeAngle k) := by
  rw [modeFrequency, tunedFrequency]
  ring

/-- Exact comparison at all angles, including the uniform mode. -/
theorem tunedFrequency_eq_half_wave_sq (θ : ℝ) :
    tunedFrequency θ = waveFrequency θ ^ 2 / 2 := by
  rw [waveFrequency_sq, laplacianSymbol, tunedFrequency]
  ring

open scoped Topology

/-- The signed sine branch has slope one at the origin. -/
private theorem signedWave_div_tendsto :
    Filter.Tendsto (fun θ : ℝ => 2 * Real.sin (θ / 2) / θ)
      (𝓝[≠] (0 : ℝ)) (𝓝 1) := by
  have hd : HasDerivAt (fun θ : ℝ => 2 * Real.sin (θ / 2)) 1 0 := by
    have h := (((hasDerivAt_id' (0 : ℝ)).div_const 2).sin).const_mul (2 : ℝ)
    norm_num at h
    exact h
  have hs := hd.tendsto_slope
  have he : slope (fun θ : ℝ => 2 * Real.sin (θ / 2)) 0 =
      (fun θ : ℝ => 2 * Real.sin (θ / 2) / θ) := by
    funext θ
    simp [slope_def_field]
  rw [he] at hs
  exact hs

/-- Linear long-wavelength scaling of the nonnegative wave frequency. -/
theorem waveFrequency_div_abs_tendsto :
    Filter.Tendsto (fun θ => waveFrequency θ / |θ|)
      (𝓝[≠] (0 : ℝ)) (𝓝 1) := by
  simpa [waveFrequency, abs_div, abs_mul] using signedWave_div_tendsto.abs

/-- Quadratic long-wavelength scaling of the tuned oscillator frequency. -/
theorem tunedFrequency_div_sq_tendsto :
    Filter.Tendsto (fun θ => tunedFrequency θ / θ ^ 2)
      (𝓝[≠] (0 : ℝ)) (𝓝 (1 / 2)) := by
  have he : (fun θ => tunedFrequency θ / θ ^ 2) =
      (fun θ => (waveFrequency θ / |θ|) ^ 2 / 2) := by
    funext θ
    rw [tunedFrequency_eq_half_wave_sq, div_pow, sq_abs, div_right_comm]
  rw [he]
  simpa using (waveFrequency_div_abs_tendsto.pow 2).div_const (2 : ℝ)

end StandingWave.PeriodicChain
