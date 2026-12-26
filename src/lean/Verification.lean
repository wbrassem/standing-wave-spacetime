/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave

/-!
# StandingWave regression examples

Run this file from the Lean project directory with `lake env lean Verification.lean`.
Each example must elaborate against the public interface. Keep this file outside
the production import tree. Logical dependencies are reported separately in
`AxiomAudit.lean`.
-/

open StandingWave

/-! ## Rotation group and its matrix representation -/

example (r₁ r₂ : NormalizedRotation) :
    r₁ * r₂ = r₂ * r₁ := by
  exact mul_comm r₁ r₂

example (r : NormalizedRotation) :
    r⁻¹ * r = 1 := by
  exact inv_mul_cancel r

example (r₁ r₂ r₃ : NormalizedRotation) :
    (r₁ * r₂) * r₃ = r₁ * (r₂ * r₃) := by
  exact mul_assoc r₁ r₂ r₃

example (r₁ r₂ : NormalizedRotation) :
    normalized_rotation_equiv_so2 (r₁ * r₂) =
      normalized_rotation_equiv_so2 r₁ *
        normalized_rotation_equiv_so2 r₂ := by
  exact normalized_rotation_equiv_so2.map_mul r₁ r₂

example :
    normalized_rotation_equiv_so2 (1 : NormalizedRotation) =
      1 := by
  exact normalized_rotation_equiv_so2.map_one

example (r : NormalizedRotation) :
    normalized_rotation_equiv_so2 r⁻¹ =
      (normalized_rotation_equiv_so2 r)⁻¹ := by
  exact normalized_rotation_equiv_so2.map_inv r

/-! ## Complete and partial transfer of quadratic magnitude -/

example :
    let r : NormalizedRotation :=
      ⟨0, 1, by norm_num⟩
    let A : OscillatorState := ⟨1, 0⟩
    let B : OscillatorState := ⟨0, 0⟩
    let output := mix_oscillators r (A, B)
    oscillator_magnitude_sq output.1 = 0 ∧
      oscillator_magnitude_sq output.2 = 1 ∧
      combined_magnitude_sq output.1 output.2 =
        combined_magnitude_sq A B := by
  norm_num [mix_oscillators, oscillator_magnitude_sq,
    combined_magnitude_sq]

example :
    let r : NormalizedRotation :=
      ⟨3 / 5, 4 / 5, by norm_num⟩
    let A : OscillatorState := ⟨1, 0⟩
    let B : OscillatorState := ⟨0, 0⟩
    let output := mix_oscillators r (A, B)
    oscillator_magnitude_sq output.1 = 9 / 25 ∧
      oscillator_magnitude_sq output.2 = 16 / 25 ∧
      combined_magnitude_sq output.1 output.2 =
        combined_magnitude_sq A B := by
  norm_num [mix_oscillators, oscillator_magnitude_sq,
    combined_magnitude_sq]

/-! ## Composition of interactions -/

example (F G H : OscillatorInteraction) :
    (F * G) * H = F * (G * H) := by
  exact mul_assoc F G H

/-!
## Two distinct entry flips

Flipping the lower-right entry and then the upper-right entry negates the
second column. Separability returns even though the final matrix changes.
-/

section DoubleFlipExperiment

private noncomputable def walkM : JointModeState :=
  !![4, 6; 2, 3]

private noncomputable def walkAfterD : JointModeState :=
  joint_mode_flip_at (1, 1) walkM

private noncomputable def walkAfterDB : JointModeState :=
  joint_mode_flip_at (0, 1) walkAfterD

private theorem initial_det : Matrix.det walkM = 0 := by
  norm_num [Matrix.det_fin_two, walkM]

private theorem first_flip_det : Matrix.det walkAfterD = -24 := by
  norm_num [Matrix.det_fin_two, walkAfterD, joint_mode_flip_at, walkM]

example : Matrix.det walkAfterDB = 0 := by
  norm_num [Matrix.det_fin_two, walkAfterDB, walkAfterD, joint_mode_flip_at, walkM]

private theorem initial_separable : joint_mode_separable walkM :=
  (joint_mode_separable_iff_det_eq_zero walkM).2 initial_det

example : ¬ joint_mode_separable walkAfterD := by
  rw [joint_mode_separable_iff_det_eq_zero, first_flip_det]
  norm_num

example : joint_mode_separable walkAfterDB :=
  (joint_mode_double_flip_separable_iff walkM (1, 1) (0, 1)).2 initial_separable

example : walkAfterDB ≠ walkM := by
  intro h
  have hb := congrArg (fun M : JointModeState => M 0 1) h
  norm_num [walkAfterDB, walkAfterD, joint_mode_flip_at, walkM] at hb

end DoubleFlipExperiment

/-! ## The public midpoint update on the three-vertex chain -/

example : (symmetric_network_midpoint_update
    exampleChain 1 1 exampleInitial 2).q = (-24 : ℝ) / 205 :=
  exampleCayley_two_hop_response

example (h : ℝ) (hh : h ≠ 0) :
    (symmetric_network_midpoint_update exampleChain 1 h exampleInitial 2).p ≠ 0 :=
  exampleCayleyAtStep_two_hop_nonzero h hh
