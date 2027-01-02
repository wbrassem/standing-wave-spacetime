/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Interaction.LocalMixing

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Mixing along finite paths

A path with `n` edges visits `n + 1` distinct vertices in order.
After the first `k` events, the vertex at index `k` is the frontier.
Every later vertex on the path still has its initial state.

If two configurations initially agree at each path vertex after the source,
their difference at the frontier equals their source difference multiplied
by the product of the first `k` transfer coefficients. The common background
may be nonzero. Vertices off the path are unrestricted.

The index counts local interactions. No duration is assigned to an event.
-/

namespace StandingWave

section PathHistory

/-- A simple path with a normalized mixing rotation assigned to each edge.
Injectivity ensures that distinct path indices designate distinct vertices. -/
structure MixingPath
    {V : Type*}
    (network : OscillatorNetwork V)
    (n : Nat) where
  vertex : Fin (n + 1) → V
  injective : Function.Injective vertex
  adjacent : ∀ i : Fin n,
    network.adjacent
      (vertex i.castSucc)
      (vertex i.succ)
  rotation : Fin n → NormalizedRotation

/-- The event at index `i` mixes the states at vertices `i` and `i + 1`. -/
def mixing_path_event
    {V : Type*}
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n)
    (i : Fin n) :
    AdmissibleEvent network := by
  have hindex :
      (i.castSucc : Fin (n + 1)) ≠ i.succ := by
    intro heq
    have hval :
        i.val = i.val + 1 :=
      congrArg Fin.val heq
    omega
  exact mixing_step network
    (path.vertex i.castSucc)
    (path.vertex i.succ)
    ⟨path.adjacent i,
      fun heq => hindex (path.injective heq)⟩
    (path.rotation i)

/-- List the mixing events in path order, starting at the source. -/
def mixing_path_history
    {V : Type*}
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n) :
    EventHistory network :=
  List.ofFn (fun i : Fin n =>
    mixing_path_event network path i)

/-- A path of length `n` produces exactly `n` events. -/
theorem mixing_path_history_length
    {V : Type*}
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n) :
    (mixing_path_history network path).length = n := by
  simp [mixing_path_history]

end PathHistory

section IntermediateStates

/-- Execute the first `k` events, allowing both the empty and full histories. -/
def mixing_path_state_after
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n)
    (X : OscillatorConfiguration V)
    (k : Fin (n + 1)) :
    OscillatorConfiguration V :=
  execute_history network
    ((mixing_path_history network path).take k.val)
    X

/-- Before the first event the configuration is unchanged. -/
theorem mixing_path_state_after_zero
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n)
    (X : OscillatorConfiguration V) :
    mixing_path_state_after network path X
      ⟨0, Nat.zero_lt_succ n⟩ = X := by
  simp [mixing_path_state_after, execute_history]

/-- Advancing the frontier by one index applies the corresponding edge event. -/
theorem mixing_path_state_after_succ
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n)
    (X : OscillatorConfiguration V)
    (i : Fin n) :
    mixing_path_state_after network path X i.succ =
      apply_admissible_event network
        (mixing_path_event network path i).val
        (mixing_path_event network path i).property
        (mixing_path_state_after network path X i.castSucc) := by
  let H : EventHistory network :=
    mixing_path_history network path
  have hi : i.val < H.length := by
    simp [H, mixing_path_history]
  have hget :
      H[i.val] = mixing_path_event network path i := by
    simp [H, mixing_path_history]
  have htake :
      H.take (i.val + 1) =
        H.take i.val ++
          [mixing_path_event network path i] := by
    rw [List.take_succ_eq_append_getElem hi]
    rw [hget]
  change
    execute_history network (H.take (i.val + 1)) X =
      apply_admissible_event network
        (mixing_path_event network path i).val
        (mixing_path_event network path i).property
        (execute_history network (H.take i.val) X)
  rw [htake, execute_history_append]
  rfl

/-- A single event leaves each path vertex beyond its target unchanged. -/
theorem mixing_path_state_after_succ_later
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n)
    (X : OscillatorConfiguration V)
    (i : Fin n)
    (j : Fin (n + 1))
    (hj : i.val + 1 < j.val) :
    mixing_path_state_after network path X
        i.succ (path.vertex j) =
      mixing_path_state_after network path X
        i.castSucc (path.vertex j) := by
  have hju :
      path.vertex j ≠ path.vertex i.castSucc := by
    intro heq
    have hidx : j = i.castSucc :=
      path.injective heq
    have hval : j.val = i.val :=
      congrArg Fin.val hidx
    omega
  have hjv :
      path.vertex j ≠ path.vertex i.succ := by
    intro heq
    have hidx : j = i.succ :=
      path.injective heq
    have hval : j.val = i.val + 1 :=
      congrArg Fin.val hidx
    omega
  rw [mixing_path_state_after_succ]
  apply apply_admissible_event_other
    network
    (mixing_path_event network path i).val
    (mixing_path_event network path i).property
    (mixing_path_state_after network path X i.castSucc)
    (path.vertex j)
  · change path.vertex j ≠ path.vertex i.castSucc
    exact hju
  · change path.vertex j ≠ path.vertex i.succ
    exact hjv

/-- After `k` events every path vertex with index greater than `k` retains
its initial state. -/
theorem mixing_path_state_after_later_eq_initial
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n)
    (X : OscillatorConfiguration V)
    (k j : Fin (n + 1))
    (hkj : k.val < j.val) :
    mixing_path_state_after network path X
      k (path.vertex j) =
        X (path.vertex j) := by
  have hmain :
      ∀ (m : Nat) (hm : m ≤ n)
        (j : Fin (n + 1)),
        m < j.val →
        mixing_path_state_after network path X
          ⟨m, Nat.lt_succ_of_le hm⟩
          (path.vertex j) =
            X (path.vertex j) := by
    intro m
    induction m with
    | zero =>
        intro hm j hj
        exact congrArg
          (fun Y : OscillatorConfiguration V =>
            Y (path.vertex j))
          (mixing_path_state_after_zero
            network path X)
    | succ m ih =>
        intro hm j hj
        have hm_lt : m < n := by
          omega
        let i : Fin n := ⟨m, hm_lt⟩
        have hj_later :
            i.val + 1 < j.val := by
          dsimp [i]
          omega
        have hstep :=
          mixing_path_state_after_succ_later
            network path X i j hj_later
        have hprev :
            mixing_path_state_after network path X
              i.castSucc (path.vertex j) =
                X (path.vertex j) := by
          have hm_le : m ≤ n := by
            omega
          have hmj : m < j.val := by
            omega
          exact ih hm_le j hmj
        exact hstep.trans hprev
  have hk : k.val ≤ n := by
    omega
  exact hmain k.val hk j hkj

/-- If the next target is initially zero, its new state is the previous
frontier state multiplied by the transfer coefficient of the current edge. -/
theorem mixing_path_frontier_step
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n)
    (X : OscillatorConfiguration V)
    (i : Fin n)
    (hzero :
      X (path.vertex i.succ) = ⟨0, 0⟩) :
    mixing_path_state_after network path X
        i.succ (path.vertex i.succ) =
      ⟨(path.rotation i).s *
          (mixing_path_state_after network path X
            i.castSucc (path.vertex i.castSucc)).q,
       (path.rotation i).s *
          (mixing_path_state_after network path X
            i.castSucc (path.vertex i.castSucc)).p⟩ := by
  let Y : OscillatorConfiguration V :=
    mixing_path_state_after network path X i.castSucc
  have hfuture :
      Y (path.vertex i.succ) = ⟨0, 0⟩ := by
    change
      mixing_path_state_after network path X
        i.castSucc (path.vertex i.succ) = _
    exact
      (mixing_path_state_after_later_eq_initial
        network path X i.castSucc i.succ
        (by simp)).trans hzero
  have hedge :
      network.adjacent
        (path.vertex i.castSucc)
        (path.vertex i.succ) ∧
      path.vertex i.castSucc ≠
        path.vertex i.succ := by
    constructor
    · exact path.adjacent i
    · intro heq
      have hidx := path.injective heq
      have hval := congrArg Fin.val hidx
      change i.val = i.val + 1 at hval
      omega
  have hevent :
      mixing_path_event network path i =
        mixing_step network
          (path.vertex i.castSucc)
          (path.vertex i.succ)
          hedge (path.rotation i) := by
    rfl
  rw [mixing_path_state_after_succ, hevent]
  exact mixing_step_zero_target
    network
    (path.vertex i.castSucc)
    (path.vertex i.succ)
    hedge (path.rotation i)
    Y hfuture

end IntermediateStates

section FrontierGain

/-- The product of the first `k` signed transfer coefficients.
At the source the empty product is one. -/
def mixing_path_gain
    {V : Type*}
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n)
    (k : Fin (n + 1)) : ℝ :=
  ((List.ofFn (fun i : Fin n =>
    (path.rotation i).s)).take k.val).prod

/-- Extending the prefix by one event multiplies its gain by the next coefficient. -/
theorem mixing_path_gain_succ
    {V : Type*}
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n)
    (i : Fin n) :
    mixing_path_gain network path i.succ =
      mixing_path_gain network path i.castSucc *
        (path.rotation i).s := by
  let coefficients : List ℝ :=
    List.ofFn (fun j : Fin n => (path.rotation j).s)
  have hi : i.val < coefficients.length := by
    simp [coefficients]
  have hget :
      coefficients[i.val] = (path.rotation i).s := by
    simp [coefficients]
  change
    (coefficients.take (i.val + 1)).prod =
      (coefficients.take i.val).prod *
        (path.rotation i).s
  rw [List.take_succ_eq_append_getElem hi, hget]
  simp

/-- If all path vertices after the source are initially zero, the frontier
state equals the source state scaled by the gain of the executed prefix. -/
theorem mixing_path_frontier_gain
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n)
    (X : OscillatorConfiguration V)
    (hzero : ∀ j : Fin (n + 1),
      j.val ≠ 0 →
        X (path.vertex j) = ⟨0, 0⟩)
    (k : Fin (n + 1)) :
    mixing_path_state_after network path X
        k (path.vertex k) =
      ⟨mixing_path_gain network path k *
          (X (path.vertex
            ⟨0, Nat.zero_lt_succ n⟩)).q,
       mixing_path_gain network path k *
          (X (path.vertex
            ⟨0, Nat.zero_lt_succ n⟩)).p⟩ := by
  have hmain :
      ∀ (m : Nat) (hm : m ≤ n),
        mixing_path_state_after network path X
            ⟨m, Nat.lt_succ_of_le hm⟩
            (path.vertex
              ⟨m, Nat.lt_succ_of_le hm⟩) =
          ⟨mixing_path_gain network path
              ⟨m, Nat.lt_succ_of_le hm⟩ *
              (X (path.vertex
                ⟨0, Nat.zero_lt_succ n⟩)).q,
           mixing_path_gain network path
              ⟨m, Nat.lt_succ_of_le hm⟩ *
              (X (path.vertex
                ⟨0, Nat.zero_lt_succ n⟩)).p⟩ := by
    intro m
    induction m with
    | zero =>
        intro hm
        rw [mixing_path_state_after_zero]
        apply OscillatorState.ext <;>
          simp [mixing_path_gain]
    | succ m ih =>
        intro hm
        have hm_lt : m < n := by
          omega
        let i : Fin n := ⟨m, hm_lt⟩
        have hz :
            X (path.vertex i.succ) =
              ⟨0, 0⟩ := by
          exact hzero i.succ (by simp)
        have hprev :
            mixing_path_state_after network path X
                i.castSucc
                (path.vertex i.castSucc) =
              ⟨mixing_path_gain network path
                  i.castSucc *
                  (X (path.vertex
                    ⟨0, Nat.zero_lt_succ n⟩)).q,
               mixing_path_gain network path
                  i.castSucc *
                  (X (path.vertex
                    ⟨0, Nat.zero_lt_succ n⟩)).p⟩ := by
          exact ih (by omega)
        change
          mixing_path_state_after network path X
              i.succ (path.vertex i.succ) =
            ⟨mixing_path_gain network path
                i.succ *
                (X (path.vertex
                  ⟨0, Nat.zero_lt_succ n⟩)).q,
             mixing_path_gain network path
                i.succ *
                (X (path.vertex
                  ⟨0, Nat.zero_lt_succ n⟩)).p⟩
        rw [mixing_path_frontier_step
          network path X i hz]
        simp only [hprev,
          mixing_path_gain_succ]
        apply OscillatorState.ext <;>
          dsimp <;> ring
  exact hmain k.val
    (Nat.le_of_lt_succ k.isLt)

/-- With initially zero downstream states, a nonzero source and a nonzero
prefix gain give a nonzero frontier state. -/
theorem mixing_path_frontier_nonzero_of_gain
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n)
    (X : OscillatorConfiguration V)
    (hzero : ∀ j : Fin (n + 1),
      j.val ≠ 0 →
        X (path.vertex j) = ⟨0, 0⟩)
    (k : Fin (n + 1))
    (hgain : mixing_path_gain network path k ≠ 0)
    (hsource :
      X (path.vertex
        ⟨0, Nat.zero_lt_succ n⟩) ≠ ⟨0, 0⟩) :
    mixing_path_state_after network path X
      k (path.vertex k) ≠ ⟨0, 0⟩ := by
  rw [mixing_path_frontier_gain
    network path X hzero k]
  intro hz
  have hq :
      mixing_path_gain network path k *
        (X (path.vertex
          ⟨0, Nat.zero_lt_succ n⟩)).q = 0 := by
    simpa using congrArg OscillatorState.q hz
  have hp :
      mixing_path_gain network path k *
        (X (path.vertex
          ⟨0, Nat.zero_lt_succ n⟩)).p = 0 := by
    simpa using congrArg OscillatorState.p hz
  apply hsource
  apply OscillatorState.ext
  · exact (mul_eq_zero.mp hq).resolve_left hgain
  · exact (mul_eq_zero.mp hp).resolve_left hgain

/-- If every edge has a nonzero transfer coefficient, every prefix has nonzero gain. -/
theorem mixing_path_gain_ne_zero
    {V : Type*}
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n)
    (hs : ∀ i : Fin n,
      (path.rotation i).s ≠ 0)
    (k : Fin (n + 1)) :
    mixing_path_gain network path k ≠ 0 := by
  have hmain :
      ∀ (m : Nat) (hm : m ≤ n),
        mixing_path_gain network path
          ⟨m, Nat.lt_succ_of_le hm⟩ ≠ 0 := by
    intro m
    induction m with
    | zero =>
        intro hm
        simp [mixing_path_gain]
    | succ m ih =>
        intro hm
        have hm_lt : m < n := by
          omega
        let i : Fin n := ⟨m, hm_lt⟩
        change
          mixing_path_gain network path i.succ ≠ 0
        rw [mixing_path_gain_succ]
        exact mul_ne_zero
          (ih (by omega))
          (hs i)
  exact hmain k.val
    (Nat.le_of_lt_succ k.isLt)

/-- A nonzero source reaches each successive frontier when every transfer
coefficient is nonzero and the remaining path vertices start at zero. -/
theorem mixing_path_frontier_nonzero
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n)
    (X : OscillatorConfiguration V)
    (hzero : ∀ j : Fin (n + 1),
      j.val ≠ 0 →
        X (path.vertex j) = ⟨0, 0⟩)
    (hs : ∀ i : Fin n,
      (path.rotation i).s ≠ 0)
    (hsource :
      X (path.vertex
        ⟨0, Nat.zero_lt_succ n⟩) ≠ ⟨0, 0⟩)
    (k : Fin (n + 1)) :
    mixing_path_state_after network path X
      k (path.vertex k) ≠ ⟨0, 0⟩ := by
  exact mixing_path_frontier_nonzero_of_gain
    network path X hzero k
    (mixing_path_gain_ne_zero
      network path hs k)
    hsource

end FrontierGain

section PathSuperposition

/-- Executing a prefix preserves pointwise differences of configurations. -/
theorem mixing_path_state_after_difference
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n)
    (X Y : OscillatorConfiguration V)
    (k : Fin (n + 1)) :
    mixing_path_state_after network path
      (oscillator_configuration_difference Y X) k =
    oscillator_configuration_difference
      (mixing_path_state_after network path Y k)
      (mixing_path_state_after network path X k) := by
  have hmain :
      ∀ (m : Nat) (hm : m ≤ n),
        mixing_path_state_after network path
          (oscillator_configuration_difference Y X)
          ⟨m, Nat.lt_succ_of_le hm⟩ =
        oscillator_configuration_difference
          (mixing_path_state_after network path Y
            ⟨m, Nat.lt_succ_of_le hm⟩)
          (mixing_path_state_after network path X
            ⟨m, Nat.lt_succ_of_le hm⟩) := by
    intro m
    induction m with
    | zero =>
        intro hm
        simp only [mixing_path_state_after_zero]
    | succ m ih =>
        intro hm
        have hm_lt : m < n := by
          omega
        let i : Fin n := ⟨m, hm_lt⟩
        have hprev :
            mixing_path_state_after network path
              (oscillator_configuration_difference Y X)
              i.castSucc =
            oscillator_configuration_difference
              (mixing_path_state_after network path Y
                i.castSucc)
              (mixing_path_state_after network path X
                i.castSucc) := by
          exact ih (by omega)
        have hedge :
            network.adjacent
              (path.vertex i.castSucc)
              (path.vertex i.succ) ∧
            path.vertex i.castSucc ≠
              path.vertex i.succ := by
          constructor
          · exact path.adjacent i
          · intro heq
            have hidx := path.injective heq
            have hval := congrArg Fin.val hidx
            change i.val = i.val + 1 at hval
            omega
        have hevent :
            mixing_path_event network path i =
              mixing_step network
                (path.vertex i.castSucc)
                (path.vertex i.succ)
                hedge (path.rotation i) := by
          rfl
        change
          mixing_path_state_after network path
            (oscillator_configuration_difference Y X)
            i.succ =
          oscillator_configuration_difference
            (mixing_path_state_after network path Y
              i.succ)
            (mixing_path_state_after network path X
              i.succ)
        rw [mixing_path_state_after_succ
              network path
              (oscillator_configuration_difference Y X)
              i,
            mixing_path_state_after_succ
              network path Y i,
            mixing_path_state_after_succ
              network path X i]
        rw [hprev, hevent]
        exact mixing_step_configuration_difference
          network
          (path.vertex i.castSucc)
          (path.vertex i.succ)
          hedge
          (path.rotation i)
          (mixing_path_state_after network path X
            i.castSucc)
          (mixing_path_state_after network path Y
            i.castSucc)
  exact hmain k.val
    (Nat.le_of_lt_succ k.isLt)

/-- When the initial states agree along the path beyond the source, the
frontier difference equals the initial source difference scaled by the prefix gain. -/
theorem mixing_path_frontier_difference_gain
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n)
    (X Y : OscillatorConfiguration V)
    (hagree : ∀ j : Fin (n + 1),
      j.val ≠ 0 →
        X (path.vertex j) = Y (path.vertex j))
    (k : Fin (n + 1)) :
    oscillator_configuration_difference
      (mixing_path_state_after network path Y k)
      (mixing_path_state_after network path X k)
      (path.vertex k) =
    ⟨mixing_path_gain network path k *
        (oscillator_configuration_difference Y X
          (path.vertex
            ⟨0, Nat.zero_lt_succ n⟩)).q,
     mixing_path_gain network path k *
        (oscillator_configuration_difference Y X
          (path.vertex
            ⟨0, Nat.zero_lt_succ n⟩)).p⟩ := by
  have hzero :
      ∀ j : Fin (n + 1),
        j.val ≠ 0 →
          oscillator_configuration_difference
            Y X (path.vertex j) = ⟨0, 0⟩ := by
    intro j hj
    simp [oscillator_configuration_difference,
      (hagree j hj).symm]
  rw [← mixing_path_state_after_difference
    network path X Y k]
  exact mixing_path_frontier_gain
    network path
    (oscillator_configuration_difference Y X)
    hzero k

/-- Distinct source states yield distinct frontier states at every prefix when
all transfer coefficients are nonzero and the downstream path states initially agree. -/
theorem mixing_path_frontier_difference_nonzero
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n)
    (X Y : OscillatorConfiguration V)
    (hagree : ∀ j : Fin (n + 1),
      j.val ≠ 0 →
        X (path.vertex j) = Y (path.vertex j))
    (hs : ∀ i : Fin n,
      (path.rotation i).s ≠ 0)
    (hsource :
      X (path.vertex
        ⟨0, Nat.zero_lt_succ n⟩) ≠
      Y (path.vertex
        ⟨0, Nat.zero_lt_succ n⟩))
    (k : Fin (n + 1)) :
    mixing_path_state_after network path Y
        k (path.vertex k) ≠
      mixing_path_state_after network path X
        k (path.vertex k) := by
  have hzero :
      ∀ j : Fin (n + 1),
        j.val ≠ 0 →
          oscillator_configuration_difference
            Y X (path.vertex j) = ⟨0, 0⟩ := by
    intro j hj
    simp [oscillator_configuration_difference,
      (hagree j hj).symm]
  let source : V :=
    path.vertex ⟨0, Nat.zero_lt_succ n⟩
  have hsource_diff :
      oscillator_configuration_difference
        Y X source ≠ ⟨0, 0⟩ := by
    intro hz
    apply hsource
    apply OscillatorState.ext
    · have hq := congrArg OscillatorState.q hz
      change
        (Y source).q - (X source).q = 0 at hq
      exact (sub_eq_zero.mp hq).symm
    · have hp := congrArg OscillatorState.p hz
      change
        (Y source).p - (X source).p = 0 at hp
      exact (sub_eq_zero.mp hp).symm
  have hnonzero :=
    mixing_path_frontier_nonzero
      network path
      (oscillator_configuration_difference Y X)
      hzero hs hsource_diff k
  rw [mixing_path_state_after_difference
    network path X Y k] at hnonzero
  intro heq
  apply hnonzero
  simp [oscillator_configuration_difference, heq]

/-- Executing a prefix preserves pointwise addition of configurations. -/
theorem mixing_path_state_after_add
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n)
    (X Y : OscillatorConfiguration V)
    (k : Fin (n + 1)) :
    mixing_path_state_after network path
      (oscillator_configuration_add X Y) k =
    oscillator_configuration_add
      (mixing_path_state_after network path X k)
      (mixing_path_state_after network path Y k) := by
  have hmain :
      ∀ (m : Nat) (hm : m ≤ n),
        mixing_path_state_after network path
          (oscillator_configuration_add X Y)
          ⟨m, Nat.lt_succ_of_le hm⟩ =
        oscillator_configuration_add
          (mixing_path_state_after network path X
            ⟨m, Nat.lt_succ_of_le hm⟩)
          (mixing_path_state_after network path Y
            ⟨m, Nat.lt_succ_of_le hm⟩) := by
    intro m
    induction m with
    | zero =>
        intro hm
        simp only [mixing_path_state_after_zero]
    | succ m ih =>
        intro hm
        have hm_lt : m < n := by
          omega
        let i : Fin n := ⟨m, hm_lt⟩
        have hprev :
            mixing_path_state_after network path
              (oscillator_configuration_add X Y)
              i.castSucc =
            oscillator_configuration_add
              (mixing_path_state_after network path X
                i.castSucc)
              (mixing_path_state_after network path Y
                i.castSucc) := by
          exact ih (by omega)
        have hedge :
            network.adjacent
              (path.vertex i.castSucc)
              (path.vertex i.succ) ∧
            path.vertex i.castSucc ≠
              path.vertex i.succ := by
          constructor
          · exact path.adjacent i
          · intro heq
            have hidx := path.injective heq
            have hval := congrArg Fin.val hidx
            change i.val = i.val + 1 at hval
            omega
        have hevent :
            mixing_path_event network path i =
              mixing_step network
                (path.vertex i.castSucc)
                (path.vertex i.succ)
                hedge (path.rotation i) := by
          rfl
        change
          mixing_path_state_after network path
            (oscillator_configuration_add X Y)
            i.succ =
          oscillator_configuration_add
            (mixing_path_state_after network path X
              i.succ)
            (mixing_path_state_after network path Y
              i.succ)
        rw [mixing_path_state_after_succ
              network path
              (oscillator_configuration_add X Y) i,
            mixing_path_state_after_succ
              network path X i,
            mixing_path_state_after_succ
              network path Y i]
        rw [hprev, hevent]
        exact mixing_step_configuration_add
          network
          (path.vertex i.castSucc)
          (path.vertex i.succ)
          hedge
          (path.rotation i)
          (mixing_path_state_after network path X
            i.castSucc)
          (mixing_path_state_after network path Y
            i.castSucc)
  exact hmain k.val
    (Nat.le_of_lt_succ k.isLt)

end PathSuperposition

end StandingWave
