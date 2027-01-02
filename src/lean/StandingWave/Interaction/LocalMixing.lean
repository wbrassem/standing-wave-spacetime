/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Core.ConfigurationAlgebra

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Conservative local mixing

A mixing event acts on two distinct adjacent vertices. The same normalized
rotation mixes the two q values and the two p values across the pair.
An internal rotation instead acts on q and p within each oscillator.

The results below describe one event, the order of two events, and the
effect of changing the initial configuration or the internal rotations.
All network statements allow arbitrary vertex types.
-/

namespace StandingWave

section MixingEvents

/-- Construct a mixing event on an ordered pair of distinct adjacent vertices. -/
def mixing_step
    {V : Type*}
    (network : OscillatorNetwork V)
    (u v : V)
    (h : network.adjacent u v ∧ u ≠ v)
    (r : NormalizedRotation) :
    AdmissibleEvent network :=
  ⟨⟨u, v, mix_oscillators r⟩, h⟩

/-- The interaction preserves the combined quadratic magnitude of the pair. -/
theorem mixing_step_conserves
    {V : Type*}
    (network : OscillatorNetwork V)
    (u v : V)
    (h : network.adjacent u v ∧ u ≠ v)
    (r : NormalizedRotation) :
    ConservesCombinedMagnitude
      (mixing_step network u v h r).val.interaction := by
  change ConservesCombinedMagnitude (mix_oscillators r)
  exact mix_oscillators_conserves r

/-- At the target, the source contributes with weight `r.s` and the initial
target state contributes with weight `r.c`. -/
theorem mixing_step_target_general
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    (u v : V)
    (h : network.adjacent u v ∧ u ≠ v)
    (r : NormalizedRotation)
    (X : OscillatorConfiguration V) :
    apply_admissible_event network
      (mixing_step network u v h r).val
      (mixing_step network u v h r).property
      X v =
        ⟨r.s * (X u).q + r.c * (X v).q,
         r.s * (X u).p + r.c * (X v).p⟩ := by
  have hvu : v ≠ u := Ne.symm h.2
  simp [apply_admissible_event, apply_pair_update,
    mixing_step, mix_oscillators, hvu]

/-- An initially zero target receives the source state scaled by `r.s`. -/
theorem mixing_step_zero_target
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    (u v : V)
    (h : network.adjacent u v ∧ u ≠ v)
    (r : NormalizedRotation)
    (X : OscillatorConfiguration V)
    (hzero : X v = ⟨0, 0⟩) :
    apply_admissible_event network
      (mixing_step network u v h r).val
      (mixing_step network u v h r).property
      X v =
        ⟨r.s * (X u).q,
         r.s * (X u).p⟩ := by
  have hvu : v ≠ u := Ne.symm h.2
  simp [apply_admissible_event, apply_pair_update,
    mixing_step, mix_oscillators, hvu, hzero]

/-- A nonzero source excites an initially zero target whenever `r.s ≠ 0`. -/
theorem mixing_step_nonzero_target
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    (u v : V)
    (h : network.adjacent u v ∧ u ≠ v)
    (r : NormalizedRotation)
    (X : OscillatorConfiguration V)
    (hzero : X v = ⟨0, 0⟩)
    (hs : r.s ≠ 0)
    (hsource : X u ≠ ⟨0, 0⟩) :
    apply_admissible_event network
      (mixing_step network u v h r).val
      (mixing_step network u v h r).property
      X v ≠ ⟨0, 0⟩ := by
  rw [mixing_step_zero_target network u v h r X hzero]
  intro hz
  have hq : r.s * (X u).q = 0 := by
    have heq := congrArg OscillatorState.q hz
    simpa using heq
  have hp : r.s * (X u).p = 0 := by
    have heq := congrArg OscillatorState.p hz
    simpa using heq
  have hu : X u = ⟨0, 0⟩ := by
    apply OscillatorState.ext
    · exact (mul_eq_zero.mp hq).resolve_left hs
    · exact (mul_eq_zero.mp hp).resolve_left hs
  exact hsource hu

end MixingEvents

section SuccessiveEvents

/-- Compute the final state at `w` after mixing from `u` to `v` and then
from `v` to `w`. The three vertices are distinct. -/
theorem mixing_steps_two_hop_target
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    (u v w : V)
    (huv : network.adjacent u v ∧ u ≠ v)
    (hvw : network.adjacent v w ∧ v ≠ w)
    (huw : u ≠ w)
    (r₁ r₂ : NormalizedRotation)
    (X : OscillatorConfiguration V) :
    apply_admissible_event network
      (mixing_step network v w hvw r₂).val
      (mixing_step network v w hvw r₂).property
      (apply_admissible_event network
        (mixing_step network u v huv r₁).val
        (mixing_step network u v huv r₁).property X) w =
      ⟨r₂.s *
          (r₁.s * (X u).q + r₁.c * (X v).q) +
          r₂.c * (X w).q,
       r₂.s *
          (r₁.s * (X u).p + r₁.c * (X v).p) +
          r₂.c * (X w).p⟩ := by
  let X₁ : OscillatorConfiguration V :=
    apply_admissible_event network
      (mixing_step network u v huv r₁).val
      (mixing_step network u v huv r₁).property X
  have hv : X₁ v =
      ⟨r₁.s * (X u).q + r₁.c * (X v).q,
       r₁.s * (X u).p + r₁.c * (X v).p⟩ := by
    dsimp [X₁]
    exact mixing_step_target_general
      network u v huv r₁ X
  have hw : X₁ w = X w := by
    dsimp [X₁]
    exact apply_admissible_event_other
      network
      (mixing_step network u v huv r₁).val
      (mixing_step network u v huv r₁).property
      X w (Ne.symm huw) (Ne.symm hvw.2)
  change
    apply_admissible_event network
      (mixing_step network v w hvw r₂).val
      (mixing_step network v w hvw r₂).property
      X₁ w = _
  rw [mixing_step_target_general
    network v w hvw r₂ X₁]
  simp [hv, hw]

/-- With `v` and `w` initially zero, two nonzero transfer coefficients carry
a nonzero excitation from `u` through `v` to `w`. -/
theorem mixing_steps_two_hop_nonzero_target
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    (u v w : V)
    (huv : network.adjacent u v ∧ u ≠ v)
    (hvw : network.adjacent v w ∧ v ≠ w)
    (huw : u ≠ w)
    (r₁ r₂ : NormalizedRotation)
    (X : OscillatorConfiguration V)
    (hvzero : X v = ⟨0, 0⟩)
    (hwzero : X w = ⟨0, 0⟩)
    (hs₁ : r₁.s ≠ 0)
    (hs₂ : r₂.s ≠ 0)
    (hsource : X u ≠ ⟨0, 0⟩) :
    apply_admissible_event network
      (mixing_step network v w hvw r₂).val
      (mixing_step network v w hvw r₂).property
      (apply_admissible_event network
        (mixing_step network u v huv r₁).val
        (mixing_step network u v huv r₁).property
        X) w ≠ ⟨0, 0⟩ := by
  let X₁ : OscillatorConfiguration V :=
    apply_admissible_event network
      (mixing_step network u v huv r₁).val
      (mixing_step network u v huv r₁).property
      X
  have hv_nonzero : X₁ v ≠ ⟨0, 0⟩ := by
    dsimp [X₁]
    exact mixing_step_nonzero_target
      network u v huv r₁ X hvzero hs₁ hsource
  have hw_zero : X₁ w = ⟨0, 0⟩ := by
    calc
      X₁ w = X w := by
        exact apply_admissible_event_other
          network
          (mixing_step network u v huv r₁).val
          (mixing_step network u v huv r₁).property
          X w (Ne.symm huw) (Ne.symm hvw.2)
      _ = ⟨0, 0⟩ := hwzero
  change
    apply_admissible_event network
      (mixing_step network v w hvw r₂).val
      (mixing_step network v w hvw r₂).property
      X₁ w ≠ ⟨0, 0⟩
  exact mixing_step_nonzero_target
    network v w hvw r₂ X₁
    hw_zero hs₂ hv_nonzero

/-- Compute the center state after mixing first from the left and then from
the right. The second event scales the first contribution by `r₂.c`. -/
theorem mixing_steps_opposing_sources_center
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    (left center right : V)
    (hLC :
      network.adjacent left center ∧
      left ≠ center)
    (hRC :
      network.adjacent right center ∧
      right ≠ center)
    (hLR : left ≠ right)
    (r₁ r₂ : NormalizedRotation)
    (X : OscillatorConfiguration V) :
    (apply_admissible_event network
      (mixing_step network right center hRC r₂).val
      (mixing_step network right center hRC r₂).property
      (apply_admissible_event network
        (mixing_step network left center hLC r₁).val
        (mixing_step network left center hLC r₁).property
        X)) center =
      ⟨r₂.s * (X right).q +
          r₂.c *
            (r₁.s * (X left).q +
             r₁.c * (X center).q),
       r₂.s * (X right).p +
          r₂.c *
            (r₁.s * (X left).p +
             r₁.c * (X center).p)⟩ := by
  let X₁ : OscillatorConfiguration V :=
    apply_admissible_event network
      (mixing_step network left center hLC r₁).val
      (mixing_step network left center hLC r₁).property
      X
  have hright : X₁ right = X right := by
    dsimp [X₁]
    have hr_left : right ≠ left := Ne.symm hLR
    have hr_center : right ≠ center := hRC.2
    simp [apply_admissible_event,
      apply_pair_update, mixing_step,
      hr_left, hr_center]
  have hcenter :
      X₁ center =
        ⟨r₁.s * (X left).q +
            r₁.c * (X center).q,
         r₁.s * (X left).p +
            r₁.c * (X center).p⟩ :=
    mixing_step_target_general
      network left center hLC r₁ X
  change
    apply_admissible_event network
      (mixing_step network right center hRC r₂).val
      (mixing_step network right center hRC r₂).property
      X₁ center = _
  rw [mixing_step_target_general
        network right center hRC r₂ X₁,
      hright, hcenter]

end SuccessiveEvents

section MixingSuperposition

/-- The target difference after one event depends on the initial differences
at both endpoints, with the same weights as the target update. -/
theorem mixing_step_target_difference
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    (u v : V)
    (h : network.adjacent u v ∧ u ≠ v)
    (r : NormalizedRotation)
    (X Y : OscillatorConfiguration V) :
    (apply_admissible_event network
      (mixing_step network u v h r).val
      (mixing_step network u v h r).property
      Y v).q -
    (apply_admissible_event network
      (mixing_step network u v h r).val
      (mixing_step network u v h r).property
      X v).q =
        r.s * ((Y u).q - (X u).q) +
        r.c * ((Y v).q - (X v).q)
    ∧
    (apply_admissible_event network
      (mixing_step network u v h r).val
      (mixing_step network u v h r).property
      Y v).p -
    (apply_admissible_event network
      (mixing_step network u v h r).val
      (mixing_step network u v h r).property
      X v).p =
        r.s * ((Y u).p - (X u).p) +
        r.c * ((Y v).p - (X v).p) := by
  constructor
  · rw [mixing_step_target_general network u v h r Y,
        mixing_step_target_general network u v h r X]
    dsimp
    ring
  · rw [mixing_step_target_general network u v h r Y,
        mixing_step_target_general network u v h r X]
    dsimp
    ring

/-- When the target states agree, a source difference produces distinct
target states whenever the transfer coefficient is nonzero. -/
theorem mixing_step_target_difference_nonzero
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    (u v : V)
    (h : network.adjacent u v ∧ u ≠ v)
    (r : NormalizedRotation)
    (X Y : OscillatorConfiguration V)
    (htarget : X v = Y v)
    (hs : r.s ≠ 0)
    (hsource : X u ≠ Y u) :
    apply_admissible_event network
      (mixing_step network u v h r).val
      (mixing_step network u v h r).property
      Y v ≠
    apply_admissible_event network
      (mixing_step network u v h r).val
      (mixing_step network u v h r).property
      X v := by
  intro hout
  obtain ⟨hq, hp⟩ :=
    mixing_step_target_difference
      network u v h r X Y
  have hvq : (Y v).q = (X v).q :=
    congrArg OscillatorState.q htarget.symm
  have hvp : (Y v).p = (X v).p :=
    congrArg OscillatorState.p htarget.symm
  have hoq := congrArg OscillatorState.q hout
  have hop := congrArg OscillatorState.p hout
  have hsq :
      r.s * ((Y u).q - (X u).q) = 0 := by
    have hz := sub_eq_zero.mpr hoq
    rw [hq, hvq, sub_self, mul_zero, add_zero] at hz
    exact hz
  have hsp :
      r.s * ((Y u).p - (X u).p) = 0 := by
    have hz := sub_eq_zero.mpr hop
    rw [hp, hvp, sub_self, mul_zero, add_zero] at hz
    exact hz
  have hu : Y u = X u := by
    apply OscillatorState.ext
    · exact sub_eq_zero.mp
        ((mul_eq_zero.mp hsq).resolve_left hs)
    · exact sub_eq_zero.mp
        ((mul_eq_zero.mp hsp).resolve_left hs)
  exact hsource hu.symm

/-- Applying the same mixing event to two configurations and taking their
difference agrees with applying the event to their difference. -/
theorem mixing_step_configuration_difference
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    (u v : V)
    (h : network.adjacent u v ∧ u ≠ v)
    (r : NormalizedRotation)
    (X Y : OscillatorConfiguration V) :
    apply_admissible_event network
      (mixing_step network u v h r).val
      (mixing_step network u v h r).property
      (oscillator_configuration_difference Y X) =
    oscillator_configuration_difference
      (apply_admissible_event network
        (mixing_step network u v h r).val
        (mixing_step network u v h r).property Y)
      (apply_admissible_event network
        (mixing_step network u v h r).val
        (mixing_step network u v h r).property X) := by
  funext w
  by_cases hwu : w = u
  · subst w
    apply OscillatorState.ext <;>
      simp [oscillator_configuration_difference,
        apply_admissible_event, apply_pair_update,
        mixing_step, mix_oscillators] <;>
      ring
  · by_cases hwv : w = v
    · subst w
      apply OscillatorState.ext <;>
        simp [oscillator_configuration_difference,
          apply_admissible_event, apply_pair_update,
          mixing_step, mix_oscillators, hwu] <;>
        ring
    · simp [oscillator_configuration_difference,
        apply_admissible_event, apply_pair_update,
        mixing_step, hwu, hwv]

/-- A mixing event preserves pointwise addition of configurations. -/
theorem mixing_step_configuration_add
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    (u v : V)
    (h : network.adjacent u v ∧ u ≠ v)
    (r : NormalizedRotation)
    (X Y : OscillatorConfiguration V) :
    apply_admissible_event network
      (mixing_step network u v h r).val
      (mixing_step network u v h r).property
      (oscillator_configuration_add X Y) =
    oscillator_configuration_add
      (apply_admissible_event network
        (mixing_step network u v h r).val
        (mixing_step network u v h r).property X)
      (apply_admissible_event network
        (mixing_step network u v h r).val
        (mixing_step network u v h r).property Y) := by
  funext w
  by_cases hwu : w = u
  · subst w
    apply OscillatorState.ext <;>
      simp [oscillator_configuration_add,
        apply_admissible_event, apply_pair_update,
        mixing_step, mix_oscillators] <;>
      ring
  · by_cases hwv : w = v
    · subst w
      apply OscillatorState.ext <;>
        simp [oscillator_configuration_add,
          apply_admissible_event, apply_pair_update,
          mixing_step, mix_oscillators, hwu] <;>
        ring
    · simp [oscillator_configuration_add,
        apply_admissible_event, apply_pair_update,
        mixing_step, hwu, hwv]

end MixingSuperposition

section ExchangeAndInternalRotation

/-- Three quarter-turn mixing events, starting on the right, exchange the
outer states with a sign change on `B` and restore the zero center. -/
theorem quarter_turn_right_first_exchange
    (A B : OscillatorState) :
    let r : NormalizedRotation :=
      ⟨0, 1, by norm_num⟩
    let first :=
      mix_oscillators r
        (B, (⟨0, 0⟩ : OscillatorState))
    let second :=
      mix_oscillators r (A, first.2)
    let third :=
      mix_oscillators r (second.2, first.1)
    second.1 = ⟨-B.q, -B.p⟩ ∧
      third.1 = ⟨0, 0⟩ ∧
      third.2 = A := by
  simp [mix_oscillators]

/-- A quarter turn transfers a pure q state to p while preserving its squared
magnitude. The inverse turn recovers the original state. -/
theorem internal_rotation_hides_and_recovers
    (a : ℝ) :
    let x : OscillatorState := ⟨a, 0⟩
    let hidden :=
      apply_rotation
        (⟨0, 1, by norm_num⟩ : NormalizedRotation)
        x
    hidden.q = 0 ∧
    hidden.p = a ∧
    oscillator_magnitude_sq hidden =
      oscillator_magnitude_sq x ∧
    apply_rotation
      (⟨0, -1, by norm_num⟩ : NormalizedRotation)
      hidden = x := by
  simp [apply_rotation, oscillator_rotate,
    oscillator_magnitude_sq]

/-- Applying the same internal rotation to both oscillators commutes with mixing. -/
theorem mixing_commutes_with_uniform_internal_rotation
    (mix spin : NormalizedRotation)
    (A B : OscillatorState) :
    mix_oscillators mix
      (apply_rotation spin A, apply_rotation spin B) =
    (apply_rotation spin
       (mix_oscillators mix (A, B)).1,
     apply_rotation spin
       (mix_oscillators mix (A, B)).2) := by
  apply Prod.ext
  · apply OscillatorState.ext <;>
      simp [mix_oscillators,
        apply_rotation, oscillator_rotate] <;>
      ring
  · apply OscillatorState.ext <;>
      simp [mix_oscillators,
        apply_rotation, oscillator_rotate] <;>
      ring

/-- For nonzero transfer, distinct internal rotations fail to commute with
mixing on the explicit input consisting of a unit q state and a zero state. -/
theorem mixing_distinct_internal_rotations_do_not_commute
    (mix spinL spinR : NormalizedRotation)
    (hs : mix.s ≠ 0)
    (hneq : spinL ≠ spinR) :
    mix_oscillators mix
      (apply_rotation spinL
        (⟨1, 0⟩ : OscillatorState),
       apply_rotation spinR
        (⟨0, 0⟩ : OscillatorState)) ≠
    (apply_rotation spinL
      (mix_oscillators mix
        ((⟨1, 0⟩ : OscillatorState),
         (⟨0, 0⟩ : OscillatorState))).1,
     apply_rotation spinR
      (mix_oscillators mix
        ((⟨1, 0⟩ : OscillatorState),
         (⟨0, 0⟩ : OscillatorState))).2) := by
  intro heq
  have hq :
      mix.s * spinL.c = spinR.c * mix.s := by
    have h := congrArg
      (fun pair : OscillatorState × OscillatorState =>
        pair.2.q) heq
    simpa [mix_oscillators,
      apply_rotation, oscillator_rotate] using h
  have hp :
      mix.s * spinL.s = spinR.s * mix.s := by
    have h := congrArg
      (fun pair : OscillatorState × OscillatorState =>
        pair.2.p) heq
    simpa [mix_oscillators,
      apply_rotation, oscillator_rotate] using h
  have hc : spinL.c = spinR.c := by
    have hzero :
        mix.s * (spinL.c - spinR.c) = 0 := by
      calc
        mix.s * (spinL.c - spinR.c) =
            mix.s * spinL.c -
              spinR.c * mix.s := by ring
        _ = 0 := sub_eq_zero.mpr hq
    exact sub_eq_zero.mp
      ((mul_eq_zero.mp hzero).resolve_left hs)
  have hsin : spinL.s = spinR.s := by
    have hzero :
        mix.s * (spinL.s - spinR.s) = 0 := by
      calc
        mix.s * (spinL.s - spinR.s) =
            mix.s * spinL.s -
              spinR.s * mix.s := by ring
        _ = 0 := sub_eq_zero.mpr hp
    exact sub_eq_zero.mp
      ((mul_eq_zero.mp hzero).resolve_left hs)
  apply hneq
  exact NormalizedRotation.ext hc hsin

end ExchangeAndInternalRotation

end StandingWave
