/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Examples.ThreeVertexComparison
import StandingWave.Interaction.LocalMixing

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Revealing relative phase by conservative mixing

Apply the same admissible interaction on the edge 0–1 to two fields with
matching vertex intensities. Read the squared magnitude at vertex 1.
The comparison is between the large-step limit and the continuous signal
at π/2. Optimality is restricted to normalized real rotations on this edge.
-/

namespace StandingWave.ChainInterference

open Filter Topology

private theorem leftEdge : exampleChain.adjacent 0 1 ∧ (0 : Fin 3) ≠ 1 := by
  exact ⟨Or.inl rfl, by decide⟩

/-- Rotate the left and centre oscillators using the existing local mixer. -/
def readoutEvent (r : NormalizedRotation) : AdmissibleEvent exampleChain :=
  mixing_step exampleChain 0 1 leftEdge r

/-- The two participating oscillators preserve their combined squared magnitude. -/
theorem readoutEvent_conserves (r : NormalizedRotation) :
    ConservesCombinedMagnitude (readoutEvent r).val.interaction :=
  mixing_step_conserves exampleChain 0 1 leftEdge r

/-- Centre intensity after applying the local event to the decoded field. -/
noncomputable def centreReadout (r : NormalizedRotation) (φ : Fin 3 → ℂ) : ℝ :=
  oscillator_magnitude_sq
    (apply_admissible_event exampleChain (readoutEvent r).val (readoutEvent r).property
      ((oscillator_configuration_complex_equiv (Fin 3)).symm φ) 1)

/-- The target mixes both real coordinates with the same weights. -/
theorem centreReadout_eq (r : NormalizedRotation) (φ : Fin 3 → ℂ) :
    centreReadout r φ =
      (r.s * (φ 0).re + r.c * (φ 1).re) ^ 2 +
      (r.s * (φ 0).im + r.c * (φ 1).im) ^ 2 := by
  exact congrArg oscillator_magnitude_sq (mixing_step_target_general exampleChain 0 1
    leftEdge r ((oscillator_configuration_complex_equiv (Fin 3)).symm φ))

private theorem weight_sq : coupling ^ 2 = 1 / 2 := by
  unfold coupling
  rw [div_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
  norm_num

/-- Equal positive weights for the source and target. -/
noncomputable def balancedReadout : NormalizedRotation :=
  ⟨coupling, coupling, by rw [weight_sq]; norm_num⟩

/-- The continuous amplitudes at 0 and 1 are in quadrature. -/
theorem centreReadout_half_pi (r : NormalizedRotation) :
    centreReadout r (signal 1 (Real.pi / 2)) = r.s ^ 2 / 4 + r.c ^ 2 / 2 := by
  rw [centreReadout_eq, signal_half_pi_apply 0, signal_half_pi_apply 1]
  norm_num [Complex.div_re, Complex.div_im, Complex.normSq_apply]
  linear_combination r.c ^ 2 * weight_sq

/-- In the limiting field the two amplitudes have the same phase. -/
theorem centreReadout_limit (r : NormalizedRotation) :
    centreReadout r limitingField =
      r.s ^ 2 / 4 + r.c ^ 2 / 2 + r.s * r.c * coupling := by
  rw [centreReadout_eq, limitingField_apply 0, limitingField_apply 1]
  norm_num [Complex.div_re, Complex.div_im, Complex.normSq_apply]
  linear_combination r.c ^ 2 * weight_sq

/-- The difference isolates the interference term. -/
theorem centreReadout_contrast (r : NormalizedRotation) :
    centreReadout r limitingField - centreReadout r (signal 1 (Real.pi / 2)) =
      r.s * r.c * coupling := by
  rw [centreReadout_limit, centreReadout_half_pi]
  ring

/-- Exact outputs for one common balanced event. -/
theorem balancedReadout_values :
    centreReadout balancedReadout (signal 1 (Real.pi / 2)) = 3 / 8 ∧
    centreReadout balancedReadout limitingField = 3 / 8 + Real.sqrt 2 / 4 := by
  rw [centreReadout_limit, centreReadout_half_pi]
  change coupling ^ 2 / 4 + coupling ^ 2 / 2 = _ ∧
    coupling ^ 2 / 4 + coupling ^ 2 / 2 + coupling * coupling * coupling = _
  rw [← pow_two, weight_sq]
  unfold coupling
  constructor <;> ring

/-- Identical initial intensities give strictly different centre readings. -/
theorem balancedReadout_distinguishes :
    (∀ v, Complex.normSq (limitingField v) =
      Complex.normSq (signal 1 (Real.pi / 2) v)) ∧
    centreReadout balancedReadout (signal 1 (Real.pi / 2)) <
      centreReadout balancedReadout limitingField := by
  refine ⟨limitingField_normSq_eq_signal, ?_⟩
  rw [balancedReadout_values.1, balancedReadout_values.2]
  exact lt_add_of_pos_right _ (by positivity)

/-- No other normalized real mixing rotation on this edge gives larger
absolute contrast for these two inputs. -/
theorem balancedReadout_optimal (r : NormalizedRotation) :
    |centreReadout r limitingField - centreReadout r (signal 1 (Real.pi / 2))| ≤
      centreReadout balancedReadout limitingField -
        centreReadout balancedReadout (signal 1 (Real.pi / 2)) := by
  rw [centreReadout_contrast, centreReadout_contrast, abs_mul]
  have hk : 0 ≤ coupling := by unfold coupling; positivity
  rw [abs_of_nonneg hk]
  apply mul_le_mul_of_nonneg_right _ hk
  change |r.s * r.c| ≤ coupling * coupling
  rw [← pow_two, weight_sq, abs_le]
  constructor
  · nlinarith [r.normalized, sq_nonneg (r.s + r.c)]
  · nlinarith [r.normalized, sq_nonneg (r.s - r.c)]

/-- The finite-step readings converge to the calculated limiting value. -/
theorem balancedReadout_tendsto :
    Tendsto (fun h => centreReadout balancedReadout
      (complex_network_midpoint_update exampleChain coupling h (signal 1 0)))
      atTop (𝓝 (3 / 8 + Real.sqrt 2 / 4)) := by
  have hc : Continuous (centreReadout balancedReadout) := by
    rw [show centreReadout balancedReadout = fun φ : Fin 3 → ℂ =>
      (balancedReadout.s * (φ 0).re + balancedReadout.c * (φ 1).re) ^ 2 +
      (balancedReadout.s * (φ 0).im + balancedReadout.c * (φ 1).im) ^ 2 from
      funext (centreReadout_eq balancedReadout)]
    fun_prop
  rw [← balancedReadout_values.2]
  exact (hc.tendsto limitingField).comp midpoint_tendsto_limitingField

end StandingWave.ChainInterference
