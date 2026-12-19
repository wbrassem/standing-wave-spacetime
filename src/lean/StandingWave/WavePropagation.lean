/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.CausalDistance

/-!
# Wave Propagation in Discrete Oscillator Networks

This module investigates wave propagation through
networks of locally interacting oscillator states.

The objective is to determine whether discrete
interaction rules can produce familiar wave
behaviour and, eventually, a continuum approximation.

No continuous spatial manifold, metric, physical
energy, or propagation law is assumed.

Temporal evolution and its conservation properties
will be introduced explicitly and tested.

The physical interpretation of the resulting
mathematical structures remains an open question.
-/

namespace StandingWave

/-!
## Conservative Local Mixing Events

We begin with discrete events that apply the
normalized pairwise mixing operation established
in `Coupling.lean`.

An event acts on two distinct adjacent sites.

The event represents one elementary state
transformation, not one unit of physical time.

No global clock, elapsed duration, propagation
speed, or continuous evolution parameter is assumed.
-/

/--
Construct an admissible local event that applies
normalized pairwise mixing to two oscillator sites.

The participating sites must be distinct and
adjacent in the underlying network.

The interaction is the concrete conservative
mixing operation from `Coupling.lean`.

This definition introduces neither a physical
clock nor a temporal evolution law.

It specifies a permitted elementary change
of network configuration.
-/
def mixing_step
    {V : Type*}
    (network : OscillatorNetwork V)
    (u v : V)
    (h : network.adjacent u v ∧ u ≠ v)
    (r : NormalizedRotation) :
    AdmissibleEvent network :=
  ⟨⟨u, v, mix_oscillators r⟩, h⟩

/--
Every normalized local mixing step preserves the
combined quadratic magnitude of its participating
oscillator states.

This follows from the conservation theorem already
established for normalized pairwise mixing.

The result concerns the mathematical quadratic
magnitude and does not identify it with physical
energy.

No physical time or propagation speed is assumed.
-/
theorem mixing_step_conserves
    {V : Type*}
    (network : OscillatorNetwork V)
    (u v : V)
    (h : network.adjacent u v ∧ u ≠ v)
    (r : NormalizedRotation) :
    ConservesCombinedMagnitude
      (mixing_step network u v h r).1.interaction := by
  change ConservesCombinedMagnitude (mix_oscillators r)
  exact mix_oscillators_conserves r

/--
A normalized local mixing event transfers a scaled
copy of the source oscillator state to an initially
zero target oscillator.

If the state at site `v` is zero, applying a mixing
event between adjacent distinct sites `u` and `v`
produces at `v` the source state scaled by the
mixing coefficient `r.s`.

This establishes an explicit algebraic mechanism
for transferring an oscillator disturbance through
one permitted local interaction.

The theorem does not assume physical time,
propagation speed, or an underlying geometry.
-/
theorem mixing_step_zero_target
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    (u v : V)
    (h : network.adjacent u v ∧ u ≠ v)
    (r : NormalizedRotation)
    (X : OscillatorConfiguration V)
    (hzero : X v = ⟨0, 0⟩) :
    apply_admissible_event network
      (mixing_step network u v h r).1
      (mixing_step network u v h r).2
      X v =
        ⟨r.s * (X u).q,
         r.s * (X u).p⟩ := by
  have hvu : v ≠ u := Ne.symm h.2
  simp [apply_admissible_event, apply_pair_update,
    mixing_step, mix_oscillators, hvu, hzero]

/--
A normalized local mixing event transfers a nonzero
disturbance to an initially zero neighboring site,
provided the source state and mixing coefficient
are both nonzero.

The result establishes that local interaction can
produce a genuine change at the target rather than
merely permitting an algebraically zero transfer.

No physical time, propagation speed, or geometric
distance is assumed.
-/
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
      (mixing_step network u v h r).1
      (mixing_step network u v h r).2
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

/--
A normalized local mixing event combines the
incoming source state with the target's existing
state.

The resulting state at site `v` is the sum of
the source state scaled by `r.s` and the
original target state scaled by `r.c`.

No assumption is made about either state
being zero or nonzero.

The contributions may reinforce or cancel.

No physical time, propagation speed, or
geometric distance is assumed.
-/
theorem mixing_step_target_general
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    (u v : V)
    (h : network.adjacent u v ∧ u ≠ v)
    (r : NormalizedRotation)
    (X : OscillatorConfiguration V) :
    apply_admissible_event network
      (mixing_step network u v h r).1
      (mixing_step network u v h r).2
      X v =
        ⟨r.s * (X u).q + r.c * (X v).q,
         r.s * (X u).p + r.c * (X v).p⟩ := by
  have hvu : v ≠ u := Ne.symm h.2
  simp [apply_admissible_event, apply_pair_update,
    mixing_step, mix_oscillators, hvu]

/--
Two consecutive normalized local mixing events
transfer oscillator contributions through a
three-site interaction chain.

The first event mixes sites `u` and `v`.
The second event mixes sites `v` and `w`.

The sites are pairwise distinct, and both
interactions are admissible.

The final state at `w` contains contributions
from all three initial oscillator states.

No initial state is required to be zero.

The result establishes an exact algebraic
two-event propagation formula, without assuming
physical elapsed time, geometric distance, or
a global clock.
-/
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
      (mixing_step network v w hvw r₂).1
      (mixing_step network v w hvw r₂).2
      (apply_admissible_event network
        (mixing_step network u v huv r₁).1
        (mixing_step network u v huv r₁).2 X) w =
      ⟨r₂.s *
          (r₁.s * (X u).q + r₁.c * (X v).q) +
          r₂.c * (X w).q,
       r₂.s *
          (r₁.s * (X u).p + r₁.c * (X v).p) +
          r₂.c * (X w).p⟩ := by
  let X₁ : OscillatorConfiguration V :=
    apply_admissible_event network
      (mixing_step network u v huv r₁).1
      (mixing_step network u v huv r₁).2 X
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
      (mixing_step network u v huv r₁).1
      (mixing_step network u v huv r₁).2
      X w (Ne.symm huw) (Ne.symm hvw.2)
  change
    apply_admissible_event network
      (mixing_step network v w hvw r₂).1
      (mixing_step network v w hvw r₂).2
      X₁ w = _
  rw [mixing_step_target_general
    network v w hvw r₂ X₁]
  simp [hv, hw]

/--
Two successive admissible mixing events can propagate
a nonzero oscillator disturbance across two edges.

The three sites are pairwise distinct, with adjacent
pairs `u,v` and `v,w`.

Initially, only the source site is required to
have a nonzero state; the intermediate and target
sites have zero states.

If both mixing coefficients are nonzero, the
final state at `w` is nonzero.

The events occur in the specified operational
order. No physical duration or universal clock
is assumed.
-/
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
      (mixing_step network v w hvw r₂).1
      (mixing_step network v w hvw r₂).2
      (apply_admissible_event network
        (mixing_step network u v huv r₁).1
        (mixing_step network u v huv r₁).2
        X) w ≠ ⟨0, 0⟩ := by
  let X₁ : OscillatorConfiguration V :=
    apply_admissible_event network
      (mixing_step network u v huv r₁).1
      (mixing_step network u v huv r₁).2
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
          (mixing_step network u v huv r₁).1
          (mixing_step network u v huv r₁).2
          X w (Ne.symm huw) (Ne.symm hvw.2)
      _ = ⟨0, 0⟩ := hwzero
  change
    apply_admissible_event network
      (mixing_step network v w hvw r₂).1
      (mixing_step network v w hvw r₂).2
      X₁ w ≠ ⟨0, 0⟩
  exact mixing_step_nonzero_target
    network v w hvw r₂ X₁
    hw_zero hs₂ hv_nonzero

/-!
## Finite Paths of Conservative Mixing Events

We extend the two-hop investigation to finite paths
of arbitrary length.

A mixing path consists of distinct oscillator sites,
successive permitted adjacencies, and a normalized
mixing operation assigned to each edge.

The path specifies an operational interaction order,
not physical elapsed time.

Restricting the initial investigation to distinct
sites prevents repeated visits from introducing
additional contributions or cancellations.
-/

/--
A finite simple path of normalized mixing interactions.

A path of length `n` contains `n + 1` sites and
`n` consecutive mixing operations.

The site mapping is injective, so no site is
visited more than once.

Every consecutive pair of sites is adjacent in
the underlying oscillator network.

A normalized rotation is assigned to each edge.

The finite indices specify operational order
only. They do not represent physical clock
readings or durations.
-/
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

/--
Construct the admissible local mixing event
associated with an edge of a finite mixing path.

Adjacency follows from the path structure.

Distinctness follows from injectivity of the
vertex mapping and the fact that consecutive
finite indices are distinct.

The resulting event uses the normalized mixing
operation assigned to the selected edge.
-/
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

/--
Construct the ordered event history associated with
a finite simple mixing path.

Each edge contributes exactly one admissible
normalized mixing event.

Events are listed in increasing path-index order,
beginning with the interaction between vertices
zero and one.

The resulting history can be executed using the
existing `execute_history` operation.

The ordering is operational and does not establish
physical elapsed time or a universal clock.
-/
def mixing_path_history
    {V : Type*}
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n) :
    EventHistory network :=
  List.ofFn (fun i : Fin n =>
    mixing_path_event network path i)

/--
The ordered event history of a mixing path contains
exactly one event for each edge of the path.

A path of length `n` therefore produces a history
containing exactly `n` discrete interaction events.

This count is structural and operational.
It does not represent physical elapsed time.
-/
theorem mixing_path_history_length
    {V : Type*}
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n) :
    (mixing_path_history network path).length = n := by
  simp [mixing_path_history]

/-!
## Intermediate States Along a Mixing Path

We investigate the configurations produced after
successive prefixes of a finite mixing history.

The prefix length counts completed interaction
events, not physical elapsed time.

These intermediate configurations will support
inductive proofs of disturbance propagation along
arbitrary finite paths.
-/

/--
The oscillator configuration obtained after executing
the first `k` events of a finite mixing path.

The finite index ensures that `k` does not exceed
the number of edges in the path.

The initial configuration is used when `k = 0`.

The definition reuses the existing event-history
execution mechanism and introduces no physical clock
or independent evolution law.
-/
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

/--
Before any mixing events have been executed,
the oscillator configuration is unchanged.

This provides the base case for induction over
the number of completed interactions.

No physical time or evolution parameter is
introduced.
-/
theorem mixing_path_state_after_zero
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n)
    (X : OscillatorConfiguration V) :
    mixing_path_state_after network path X
      ⟨0, Nat.zero_lt_succ n⟩ = X := by
  simp [mixing_path_state_after, execute_history]

/--
The configuration after `i + 1` mixing events is
obtained by applying the event at edge `i` to the
configuration after the first `i` events.

The event history follows the ordering of the
finite simple mixing path.

This establishes the successor recurrence needed
for induction over arbitrary finite paths.

The indices count completed interactions, not
units of physical elapsed time.
-/
theorem mixing_path_state_after_succ
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n)
    (X : OscillatorConfiguration V)
    (i : Fin n) :
    mixing_path_state_after network path X i.succ =
      apply_admissible_event network
        (mixing_path_event network path i).1
        (mixing_path_event network path i).2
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
        (mixing_path_event network path i).1
        (mixing_path_event network path i).2
        (execute_history network (H.take i.val) X)
  rw [htake, execute_history_append]
  rfl

/--
Executing the next mixing event leaves every
later vertex of the simple path unchanged.

The event at index `i` acts only on the vertices
at indices `i` and `i + 1`.

Any vertex at an index strictly greater than
`i + 1` is distinct from both participants
because the path's vertex mapping is injective.

Consequently, its oscillator state is unchanged
by this event.

The result concerns operational event ordering,
not physical elapsed time.
-/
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
    (mixing_path_event network path i).1
    (mixing_path_event network path i).2
    (mixing_path_state_after network path X i.castSucc)
    (path.vertex j)
  · change path.vertex j ≠ path.vertex i.castSucc
    exact hju
  · change path.vertex j ≠ path.vertex i.succ
    exact hjv

/--
Executing the first `k` events of a finite simple
mixing path leaves every later path vertex unchanged.

For any path indices `k` and `j` with `k < j`,
the state at vertex `j` after the first `k`
interactions equals its initial state.

The proof proceeds by induction on the number
of completed events.

The base case follows from the zero-event theorem.

The induction step uses the previously established
fact that the next mixing event leaves all later
vertices unchanged.

Injectivity of the path ensures that earlier
interactions cannot revisit later vertices.

The result concerns discrete operational ordering,
not physical elapsed time.
-/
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

/--
At the advancing frontier of a simple mixing path,
the next vertex receives the current frontier state
scaled by the next mixing coefficient.

The next vertex is assumed to have zero state in
the initial configuration.

Because the path contains no repeated vertices,
the untouched-future invariant ensures that this
vertex remains zero until its own mixing event.

The result follows from the successor recurrence
and the established one-hop zero-target theorem.

No physical elapsed time, propagation speed, or
geometric distance is assumed.
-/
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

/-!
## Cumulative Transfer Along Finite Mixing Paths

We define the cumulative coefficient associated
with the first `k` mixing events of a simple path.

The coefficient is the product of the mixing
coefficients assigned to those events.

It is an algebraic transfer factor, not a
physical propagation speed or elapsed time.
-/

/--
The cumulative transfer coefficient for the first
`k` interactions of a finite simple mixing path.

The empty product is one.

Each additional event contributes its normalized
mixing coefficient `s`.

This definition introduces no physical time
or geometric distance.
-/
def mixing_path_gain
    {V : Type*}
    (network : OscillatorNetwork V)
    {n : Nat}
    (path : MixingPath network n)
    (k : Fin (n + 1)) : ℝ :=
  ((List.ofFn (fun i : Fin n =>
    (path.rotation i).s)).take k.val).prod

/--
The cumulative transfer coefficient after one
additional mixing event is the previous coefficient
multiplied by the new event's mixing coefficient.

This is the multiplicative recurrence underlying
amplitude transfer along arbitrary finite paths.

No physical evolution parameter is assumed.
-/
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

/--
The oscillator state reaching the frontier of a
finite simple mixing path equals the initial
source state multiplied by the cumulative
mixing coefficient.

All path vertices except the initial source
are assumed to have zero initial state.

The result holds for every prefix length,
including zero, and for arbitrary normalized
mixing coefficients.

The proof combines:

* The zero-event base case.
* The frontier transfer recurrence.
* The cumulative gain recurrence.

No physical clock, elapsed duration, geometric
distance, or continuous propagation law is assumed.
-/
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

/--
A nonzero initial oscillator state produces a
nonzero frontier state whenever the cumulative
transfer coefficient is nonzero.

All downstream path vertices initially have
zero oscillator state.

The result holds at any prefix of a finite
simple mixing path, including the zero-length
prefix.

No physical propagation speed or elapsed
time is assumed.
-/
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

/--
The cumulative transfer coefficient along a finite
simple mixing path is nonzero whenever every mixing
coefficient on the path is nonzero.

The result holds for every prefix, including the
zero-length prefix, whose cumulative gain is one.

The proof proceeds by induction on the number of
completed mixing events, using the established
multiplicative recurrence for cumulative gain.

This is an algebraic statement about finite products.
It does not establish a physical propagation speed
or elapsed time.
-/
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

/--
A nonzero oscillator disturbance propagates along
every prefix of a finite simple mixing path when
all mixing coefficients are nonzero.

All path vertices except the source initially have
zero oscillator states.

The conclusion holds for arbitrary finite path
lengths, including a path with no edges.

The proof combines the nonzero cumulative gain
theorem with the established nonzero frontier
transfer theorem.

The result establishes constructive propagation
through a specified sequence of conservative local
interactions.

It does not establish physical elapsed time,
propagation speed, or a continuous wave equation.
-/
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

/--
The difference between two configurations at the
target of a common normalized mixing event obeys
the same linear mixing rule as the oscillator states.

The configurations may contain arbitrary nonzero
background oscillator states.

For each component, the output difference is the
sum of the source difference scaled by `r.s` and
the target difference scaled by `r.c`.

No assumption is made that either configuration
contains zero oscillator states.

This establishes the algebraic basis for studying
disturbances relative to an active background.

The result does not assume a stationary background,
physical elapsed time, or a propagation speed.
-/
theorem mixing_step_target_difference
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    (u v : V)
    (h : network.adjacent u v ∧ u ≠ v)
    (r : NormalizedRotation)
    (X Y : OscillatorConfiguration V) :
    (apply_admissible_event network
      (mixing_step network u v h r).1
      (mixing_step network u v h r).2
      Y v).q -
    (apply_admissible_event network
      (mixing_step network u v h r).1
      (mixing_step network u v h r).2
      X v).q =
        r.s * ((Y u).q - (X u).q) +
        r.c * ((Y v).q - (X v).q)
    ∧
    (apply_admissible_event network
      (mixing_step network u v h r).1
      (mixing_step network u v h r).2
      Y v).p -
    (apply_admissible_event network
      (mixing_step network u v h r).1
      (mixing_step network u v h r).2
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

/--
A nonzero source disturbance propagates into a
neighboring site whose background states agree.

Two configurations are subjected to the same
normalized local mixing event.

Initially, the configurations agree at the target
site but differ at the source site.

If the mixing coefficient `s` is nonzero, the
resulting configurations differ at the target.

No oscillator state is required to be zero.

This establishes nonzero disturbance transfer
relative to an arbitrary background configuration.

The result does not assume a stationary background,
physical time, or geometric distance.
-/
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
      (mixing_step network u v h r).1
      (mixing_step network u v h r).2
      Y v ≠
    apply_admissible_event network
      (mixing_step network u v h r).1
      (mixing_step network u v h r).2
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

/-!
## Disturbances Relative to Arbitrary Backgrounds

A disturbance is represented by the pointwise
difference between two oscillator configurations.

We investigate whether conservative local mixing
acts on this difference independently of the
background configuration.

No stationary background or physical time
evolution is assumed.
-/

/--
The pointwise difference between two oscillator
configurations.

The first configuration is interpreted as the
perturbed state and the second as the reference
background.

Both oscillator components are subtracted.

The construction is algebraic and does not assume
that either configuration is physically stationary.
-/
def oscillator_configuration_difference
    {V : Type*}
    (Y X : OscillatorConfiguration V) :
    OscillatorConfiguration V :=
  fun w =>
    ⟨(Y w).q - (X w).q,
     (Y w).p - (X w).p⟩

/--
Normalized local mixing commutes with taking
the pointwise difference of two configurations.

Applying the same mixing event to a disturbance
configuration produces exactly the difference
between the separately updated configurations.

This holds at every network site, including
both participating sites and all other sites.

The result follows from the linearity of the
concrete normalized mixing operation.

No initial oscillator state is required to
vanish, and no physical clock or stationary
background is assumed.
-/
theorem mixing_step_configuration_difference
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    (u v : V)
    (h : network.adjacent u v ∧ u ≠ v)
    (r : NormalizedRotation)
    (X Y : OscillatorConfiguration V) :
    apply_admissible_event network
      (mixing_step network u v h r).1
      (mixing_step network u v h r).2
      (oscillator_configuration_difference Y X) =
    oscillator_configuration_difference
      (apply_admissible_event network
        (mixing_step network u v h r).1
        (mixing_step network u v h r).2 Y)
      (apply_admissible_event network
        (mixing_step network u v h r).1
        (mixing_step network u v h r).2 X) := by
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

/--
Executing any prefix of a finite mixing path
commutes with taking configuration differences.

The difference between two configurations after
the same sequence of mixing events equals the
result of applying those events directly to
their initial difference configuration.

This holds at every network vertex and for
arbitrary initial oscillator states.

The proof proceeds by induction on the number
of completed events, using the successor
recurrence and the linearity of a single
normalized local mixing event.

No stationary background, physical clock,
geometric distance, or propagation speed
is assumed.
-/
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

/--
The disturbance reaching the frontier of a finite
simple mixing path equals the initial source
disturbance multiplied by the cumulative mixing
coefficient.

Two configurations undergo the same ordered
sequence of normalized mixing events.

The configurations initially agree at every
path vertex except possibly the source.

No oscillator state is required to be zero.
In particular, the background may contain
arbitrary nonzero oscillator states.

The result follows by combining the linearity
of finite mixing histories with the exact
frontier-gain theorem applied to the initial
difference configuration.

No stationary background, physical clock,
geometric distance, or propagation speed
is assumed.
-/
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

/--
A nonzero disturbance propagates along every prefix
of a finite simple mixing path through an arbitrary
oscillator background.

Two configurations undergo the same sequence of
normalized local mixing events.

Initially, they agree at every path vertex except
the source, where their oscillator states differ.

If every mixing coefficient is nonzero, the
configurations differ at the advancing frontier
after every corresponding prefix of the history.

No oscillator state is required to be zero.

The proof applies the established nonzero
propagation theorem to the initial configuration
difference, using linearity of the mixing history.

The result assumes a common prescribed interaction
history and does not establish autonomous dynamics,
physical elapsed time, or propagation speed.
-/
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

/-!
## Superposition of Oscillator Disturbances

We investigate whether independent oscillator
configurations combine linearly under normalized
local mixing.

The objective is to establish the algebraic
foundation for studying multiple simultaneous
disturbances, including possible reinforcement,
cancellation, and propagation through one another.

No wave equation, physical measurement rule,
or autonomous interaction schedule is assumed.
-/

/--
Pointwise addition of two oscillator configurations.

At every network vertex, the two oscillator
states are added componentwise.

This operation provides an algebraic representation
of superposed disturbances.

It does not assume that superposition represents
a physical wave phenomenon.
-/
def oscillator_configuration_add
    {V : Type*}
    (X Y : OscillatorConfiguration V) :
    OscillatorConfiguration V :=
  fun w =>
    ⟨(X w).q + (Y w).q,
     (X w).p + (Y w).p⟩

/--
Normalized local mixing preserves pointwise
addition of oscillator configurations.

Applying a common mixing event to the sum
of two configurations produces the sum of
their separately updated configurations.

This equality holds at every network vertex,
including both participating sites and all
unaffected sites.

The result establishes additivity of the
concrete local mixing operation.

It does not establish that distinct disturbances
pass through one another without scattering,
nor does it impose a physical time evolution law.
-/
theorem mixing_step_configuration_add
    {V : Type*} [DecidableEq V]
    (network : OscillatorNetwork V)
    (u v : V)
    (h : network.adjacent u v ∧ u ≠ v)
    (r : NormalizedRotation)
    (X Y : OscillatorConfiguration V) :
    apply_admissible_event network
      (mixing_step network u v h r).1
      (mixing_step network u v h r).2
      (oscillator_configuration_add X Y) =
    oscillator_configuration_add
      (apply_admissible_event network
        (mixing_step network u v h r).1
        (mixing_step network u v h r).2 X)
      (apply_admissible_event network
        (mixing_step network u v h r).1
        (mixing_step network u v h r).2 Y) := by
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

/--
Executing any prefix of a finite mixing path
preserves pointwise addition of oscillator
configurations.

The evolution of two superposed configurations
equals the sum of their separate evolutions
under the same ordered sequence of normalized
local mixing events.

The result holds at every network vertex,
for arbitrary initial configurations and
every finite path prefix.

The proof proceeds by induction on the number
of completed mixing events, using the additivity
of a single normalized local mixing event.

This establishes finite-history superposition,
but does not by itself establish transparent
passage of colliding disturbances, autonomous
dynamics, or physical propagation speed.
-/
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

/--
Two local mixing events deliver contributions
from distinct source vertices into a common
target vertex.

The first event mixes the left source with
the center. The second mixes the right source
with the same center.

All three vertices are distinct, and each
source is adjacent to the center.

The resulting center state is an explicit
linear combination of its initial state and
the two source states.

The result holds for arbitrary initial
oscillator configurations, including nonzero
background states.

The order of the two events is prescribed.
No simultaneous interaction, physical clock,
or autonomous evolution law is assumed.
-/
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
      (mixing_step network right center hRC r₂).1
      (mixing_step network right center hRC r₂).2
      (apply_admissible_event network
        (mixing_step network left center hLC r₁).1
        (mixing_step network left center hLC r₁).2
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
      (mixing_step network left center hLC r₁).1
      (mixing_step network left center hLC r₁).2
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
      (mixing_step network right center hRC r₂).1
      (mixing_step network right center hRC r₂).2
      X₁ center = _
  rw [mixing_step_target_general
        network right center hRC r₂ X₁,
      hright, hcenter]

/--
Three quarter-turn mixing interactions exchange
two endpoint disturbances when the right source
interacts with the center first.

The initial ordered three-site state is `(A, 0, B)`.

The interactions are applied in the order:
1. Right with center.
2. Left with center.
3. Center with right.

The final ordered three-site state is
`(-B, 0, A)`, with negation taken componentwise.

This is an algebraic calculation involving
ordered pairwise interactions. It does not
establish an autonomous event-selection law
or physical simultaneous propagation.
-/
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

/--
An internal quarter-turn can transfer all of an
oscillator's initially observable q component into
its p component, and a reverse quarter-turn
recovers the original state.

The intermediate state has zero q component,
but retains the original amplitude in p.

The quadratic magnitude is conserved.

This establishes reversible hiding and recovery
of a component under internal oscillator rotation.

It does not describe a collision, prescribe
physical time evolution, or identify the
quadratic magnitude with physical energy.
-/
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

/--
Applying the same internal normalized rotation to
both oscillator states commutes with normalized
mixing between those states.

Rotating the internal coordinates before mixing
produces the same pair of oscillator states as
mixing first and then rotating both outputs.

The result holds for arbitrary normalized rotations
and arbitrary oscillator states.

This establishes compatibility between uniform
internal rotation and pairwise oscillator mixing.

It does not assert commutativity of overlapping
inter-node mixing events, nor does it establish
an autonomous physical evolution law.
-/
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

/--
Distinct internal rotations on two oscillator
sites do not commute universally with nontrivial
inter-node mixing.

For any two distinct normalized internal rotations,
and any normalized mixing operation whose transfer
coefficient `s` is nonzero, the initial pair
`((1, 0), (0, 0))` witnesses a failure of
commutativity.

The proof compares the second output oscillator.
Equality of both components would force the two
internal rotations to have identical coefficients,
contradicting their distinctness.

This is an algebraic obstruction to commuting
nonuniform internal rotations with local mixing.

It does not prescribe a physical evolution law
or establish wave propagation or interference.
-/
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

/-!
## Simultaneous Three-Site Coupling

Investigate a candidate joint evolution generator
for a three-site chain.

Each oscillator has two state components. The
generator combines internal q-p exchange with
symmetric coupling between neighboring sites.

Both neighbors contribute to the center through
a single algebraic rule. No ordering between
the left and right interactions is selected.

The generator is a candidate for subsequent
dynamical investigation, not an established
physical evolution law.
-/

/--
A simultaneous local coupling generator for
three oscillator states arranged as left,
center, and right.

The generator combines an internal oscillator
rotation with symmetric nearest-neighbor
coupling of strength `κ`.

The output describes a candidate rate of change
for each oscillator state.

No continuous evolution has yet been constructed,
and no physical time interpretation is assumed.
-/
def symmetric_three_site_generator
    (κ : ℝ)
    (L C R : OscillatorState) :
    OscillatorState × OscillatorState × OscillatorState :=
  (⟨L.p + κ * C.p,
     -(L.q + κ * C.q)⟩,
   ⟨C.p + κ * (L.p + R.p),
     -(C.q + κ * (L.q + R.q))⟩,
   ⟨R.p + κ * C.p,
     -(R.q + κ * C.q)⟩)

/--
The simultaneous three-site generator is
orthogonal to the current configuration
under the standard quadratic pairing.

Consequently, the formal rate of change of
the sum of the three oscillator quadratic
magnitudes vanishes.

This identity holds for arbitrary oscillator
states and every real coupling strength `κ`.

The theorem establishes an algebraic conservation
condition for the generator. It does not yet
construct or verify a finite evolution map,
nor does it establish wave propagation,
interference, or transparent passage.
-/
theorem symmetric_three_site_generator_quadratic_rate
    (κ : ℝ)
    (L C R : OscillatorState) :
    let d :=
      symmetric_three_site_generator κ L C R
    L.q * d.1.q + L.p * d.1.p +
    C.q * d.2.1.q + C.p * d.2.1.p +
    R.q * d.2.2.q + R.p * d.2.2.p = 0 := by
  dsimp [symmetric_three_site_generator]
  ring

/--
The symmetric three-site generator maps an
antisymmetric endpoint configuration with a
zero center to another configuration of the
same antisymmetric form.

For initial states `(A, 0, -A)`, the center
component of the generator vanishes, and
the endpoint components are opposite internal
rotations.

The result is independent of the coupling
strength `κ`.

This establishes an algebraic invariant
subspace of the candidate generator.

It does not construct continuous evolution
or establish whether propagating disturbances
can pass through one another.
-/
theorem symmetric_three_site_generator_antisymmetric
    (κ : ℝ)
    (A : OscillatorState) :
    symmetric_three_site_generator κ
      A
      ⟨0, 0⟩
      ⟨-A.q, -A.p⟩ =
    (⟨A.p, -A.q⟩,
     ⟨0, 0⟩,
     ⟨-A.p, A.q⟩) := by
  simp [symmetric_three_site_generator]

/-!
## Simultaneous Evolution on Finite Networks

Extend the three-site symmetric coupling generator
to arbitrary finite oscillator networks.

Each vertex retains one two-component oscillator
state. Contributions from all adjacent vertices
are combined in a single local generator.

The construction does not prescribe an ordering
among interactions with different neighbors.

The generator is a candidate evolution law.
No continuous flow or physical time interpretation
is assumed.
-/

/--
A simultaneous local coupling generator on an
arbitrary finite oscillator network.

The q component receives the local p component
and the sum of adjacent p components, weighted
by the coupling coefficient `κ`.

The p component receives the negative of the
corresponding q contributions.

Every node retains exactly two real components,
regardless of its number of neighbors.

Adjacency is symmetric but need not be
irreflexive. Thus self-adjacency, if present,
contributes to the sum.

The definition specifies a candidate generator,
not an already constructed finite evolution.
-/
noncomputable def symmetric_network_generator
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (X : OscillatorConfiguration V) :
    OscillatorConfiguration V := by
  classical
  exact fun v =>
    ⟨(X v).p + κ *
        ∑ w : V,
          if network.adjacent v w then
            (X w).p
          else 0,
     -((X v).q + κ *
        ∑ w : V,
          if network.adjacent v w then
            (X w).q
          else 0)⟩

/--
The simultaneous finite-network generator is
orthogonal to the current configuration under
the standard quadratic pairing.

For any finite network with symmetric adjacency,
the total quadratic-magnitude rate vanishes.

The proof pairs cross terms associated with
opposite orientations of each adjacency relation.

The identity holds for arbitrary configurations
and every real coupling coefficient `κ`.

This is an infinitesimal conservation condition.
It does not yet construct a continuous flow or
prove finite-step conservation, propagation,
interference, or transparent passage.
-/
theorem symmetric_network_generator_quadratic_rate
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (X : OscillatorConfiguration V) :
    (Finset.univ : Finset V).sum
      (fun v : V =>
        (X v).q *
          (symmetric_network_generator
            network κ X v).q +
        (X v).p *
          (symmetric_network_generator
            network κ X v).p) = 0 := by
  classical
  have hcross :
      (∑ v : V,
        (X v).q *
          (∑ w : V,
            if network.adjacent v w then
              (X w).p else 0)) =
      (∑ v : V,
        (X v).p *
          (∑ w : V,
            if network.adjacent v w then
              (X w).q else 0)) := by
    calc
      _ = ∑ v : V, ∑ w : V,
            if network.adjacent v w then
              (X v).q * (X w).p else 0 := by
          apply Finset.sum_congr rfl
          intro v hv
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro w hw
          split_ifs <;> simp
      _ = ∑ w : V, ∑ v : V,
            if network.adjacent v w then
              (X v).q * (X w).p else 0 := by
          rw [Finset.sum_comm]
      _ = ∑ w : V, ∑ v : V,
            if network.adjacent w v then
              (X w).p * (X v).q else 0 := by
          apply Finset.sum_congr rfl
          intro w hw
          apply Finset.sum_congr rfl
          intro v hv
          by_cases ha : network.adjacent v w
          · have hb : network.adjacent w v :=
              network.symmetric v w ha
            simp [ha, hb, mul_comm]
          · have hb : ¬ network.adjacent w v := by
              intro h
              exact ha (network.symmetric w v h)
            simp [ha, hb]
      _ = ∑ w : V,
            (X w).p *
              (∑ v : V,
                if network.adjacent w v then
                  (X v).q else 0) := by
          apply Finset.sum_congr rfl
          intro w hw
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro v hv
          split_ifs <;> simp
  have hstep (v : V) :
      (X v).q *
        (symmetric_network_generator network κ X v).q +
      (X v).p *
        (symmetric_network_generator network κ X v).p =
      κ * (
        (X v).q *
          (∑ w : V,
            if network.adjacent v w then
              (X w).p else 0) -
        (X v).p *
          (∑ w : V,
            if network.adjacent v w then
              (X w).q else 0)) := by
    dsimp [symmetric_network_generator]
    ring
  calc
    _ = ∑ v : V,
          κ * (
            (X v).q *
              (∑ w : V,
                if network.adjacent v w then
                  (X w).p else 0) -
            (X v).p *
              (∑ w : V,
                if network.adjacent v w then
                  (X w).q else 0)) := by
          apply Finset.sum_congr rfl
          intro v hv
          exact hstep v
    _ = κ * (
          (∑ v : V,
            (X v).q *
              (∑ w : V,
                if network.adjacent v w then
                  (X w).p else 0)) -
          (∑ v : V,
            (X v).p *
              (∑ w : V,
                if network.adjacent v w then
                  (X w).q else 0))) := by
          rw [← Finset.sum_sub_distrib,
              Finset.mul_sum]
    _ = 0 := by
          rw [hcross]
          ring

/-!
## Conservative Finite Evolution

Investigate finite updates generated by the
simultaneous finite-network coupling law.

The implicit midpoint rule is considered as
a candidate exact quadratic-conserving update.

The step parameter is algebraic and is not
yet identified with physical elapsed time.
-/

/--
The componentwise midpoint of two oscillator
configurations.

Each node's q and p coordinates are averaged
independently.

The construction is defined on arbitrary
vertex types and requires no network geometry.

It provides the intermediate configuration
used by the implicit midpoint update.
-/
noncomputable def oscillator_configuration_midpoint
    {V : Type*}
    (X Y : OscillatorConfiguration V) :
    OscillatorConfiguration V :=
  fun v =>
    ⟨((X v).q + (Y v).q) / 2,
     ((X v).p + (Y v).p) / 2⟩

/--
Any pair of configurations satisfying the implicit
midpoint update for the symmetric finite-network
generator has equal total quadratic magnitude.

The midpoint equation is imposed componentwise
at every network vertex.

The proof uses the difference-of-squares identity
and the established infinitesimal quadratic
conservation theorem.

The result holds for any finite symmetric network,
any real coupling coefficient, and any real
step parameter.

This theorem does not establish existence or
uniqueness of a midpoint solution.

It also does not identify quadratic magnitude
with physical energy or establish physical
propagation speed.
-/
theorem symmetric_network_midpoint_conserves
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (X Y : OscillatorConfiguration V)
    (hstep : ∀ v : V,
      (Y v).q - (X v).q =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y) v).q
      ∧
      (Y v).p - (X v).p =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y) v).p) :
    (∑ v : V, oscillator_magnitude_sq (Y v)) =
      ∑ v : V, oscillator_magnitude_sq (X v) := by
  classical
  let Z := oscillator_configuration_midpoint X Y
  have hrate :=
    symmetric_network_generator_quadratic_rate
      network κ Z
  have hvertex (v : V) :
      oscillator_magnitude_sq (Y v) -
        oscillator_magnitude_sq (X v) =
      2 * h *
        ((Z v).q *
          (symmetric_network_generator network κ Z v).q +
         (Z v).p *
          (symmetric_network_generator network κ Z v).p) := by
    obtain ⟨hq, hp⟩ := hstep v
    change
      (Y v).q - (X v).q =
        h * (symmetric_network_generator
          network κ Z v).q at hq
    change
      (Y v).p - (X v).p =
        h * (symmetric_network_generator
          network κ Z v).p at hp
    have hmidq :
        (X v).q + (Y v).q =
          2 * (Z v).q := by
      dsimp [Z, oscillator_configuration_midpoint]
      ring
    have hmidp :
        (X v).p + (Y v).p =
          2 * (Z v).p := by
      dsimp [Z, oscillator_configuration_midpoint]
      ring
    calc
      oscillator_magnitude_sq (Y v) -
          oscillator_magnitude_sq (X v) =
        ((Y v).q - (X v).q) *
          ((X v).q + (Y v).q) +
        ((Y v).p - (X v).p) *
          ((X v).p + (Y v).p) := by
            dsimp [oscillator_magnitude_sq]
            ring
      _ = 2 * h *
            ((Z v).q *
              (symmetric_network_generator
                network κ Z v).q +
             (Z v).p *
              (symmetric_network_generator
                network κ Z v).p) := by
            rw [hmidq, hmidp, hq, hp]
            ring
  have hsum :
      (Finset.univ : Finset V).sum
        (fun v : V =>
          oscillator_magnitude_sq (Y v) -
            oscillator_magnitude_sq (X v)) = 0 := by
    calc
      _ = ∑ v : V,
            2 * h *
              ((Z v).q *
                (symmetric_network_generator
                  network κ Z v).q +
               (Z v).p *
                (symmetric_network_generator
                  network κ Z v).p) := by
              apply Finset.sum_congr rfl
              intro v hv
              exact hvertex v
      _ = 2 * h *
            (Finset.univ : Finset V).sum
              (fun v : V =>
                (Z v).q *
                  (symmetric_network_generator
                    network κ Z v).q +
                (Z v).p *
                  (symmetric_network_generator
                    network κ Z v).p) := by
              rw [Finset.mul_sum]
      _ = 0 := by
              rw [hrate]
              ring
  rw [Finset.sum_sub_distrib] at hsum
  exact sub_eq_zero.mp hsum

/--
The simultaneous finite-network coupling generator
preserves pointwise addition of configurations.

Applying the generator to the sum of two
configurations equals the sum of their
separately generated outputs.

The result holds for every finite network,
arbitrary real coupling strength, and arbitrary
initial configurations.

No symmetry assumption is needed beyond the
network structure, and no physical evolution
parameter is introduced.

This establishes additivity, one ingredient
needed to prove uniqueness of the implicit
midpoint update.
-/
theorem symmetric_network_generator_add
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (X Y : OscillatorConfiguration V) :
    symmetric_network_generator network κ
        (oscillator_configuration_add X Y) =
      oscillator_configuration_add
        (symmetric_network_generator network κ X)
        (symmetric_network_generator network κ Y) := by
  classical
  funext v
  have hsum (f g : V → ℝ) :
      (Finset.univ : Finset V).sum
        (fun w : V =>
          if network.adjacent v w then
            f w + g w else 0) =
      (Finset.univ : Finset V).sum
        (fun w : V =>
          if network.adjacent v w then
            f w else 0) +
      (Finset.univ : Finset V).sum
        (fun w : V =>
          if network.adjacent v w then
            g w else 0) := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro w hw
    by_cases ha : network.adjacent v w <;>
      simp [ha]
  apply OscillatorState.ext
  · change
        ((X v).p + (Y v).p) +
          κ * (∑ w : V,
            if network.adjacent v w then
              (X w).p + (Y w).p else 0) =
        ((X v).p +
          κ * (∑ w : V,
            if network.adjacent v w then
              (X w).p else 0)) +
        ((Y v).p +
          κ * (∑ w : V,
            if network.adjacent v w then
              (Y w).p else 0))
    rw [hsum
      (fun w => (X w).p)
      (fun w => (Y w).p)]
    ring
  · change
        -(((X v).q + (Y v).q) +
          κ * (∑ w : V,
            if network.adjacent v w then
              (X w).q + (Y w).q else 0)) =
        -((X v).q +
          κ * (∑ w : V,
            if network.adjacent v w then
              (X w).q else 0)) +
        -((Y v).q +
          κ * (∑ w : V,
            if network.adjacent v w then
              (Y w).q else 0))
    rw [hsum
      (fun w => (X w).q)
      (fun w => (Y w).q)]
    ring

/--
The simultaneous finite-network generator
commutes with pointwise configuration differences.

Applying the generator to the difference between
two configurations gives the difference between
their separately generated outputs.

This holds for arbitrary configurations, coupling
strengths, and finite oscillator networks.

The result is a consequence of the linear
structure of the candidate generator.

Together with the quadratic-rate identity,
it provides an ingredient for proving
uniqueness of the implicit midpoint update.

No continuous evolution or physical time
interpretation is assumed.
-/
theorem symmetric_network_generator_difference
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (X Y : OscillatorConfiguration V) :
    symmetric_network_generator network κ
        (oscillator_configuration_difference Y X) =
      oscillator_configuration_difference
        (symmetric_network_generator network κ Y)
        (symmetric_network_generator network κ X) := by
  classical
  funext v
  have hsum (f g : V → ℝ) :
      (Finset.univ : Finset V).sum
        (fun w : V =>
          if network.adjacent v w then
            f w - g w else 0) =
      (Finset.univ : Finset V).sum
        (fun w : V =>
          if network.adjacent v w then
            f w else 0) -
      (Finset.univ : Finset V).sum
        (fun w : V =>
          if network.adjacent v w then
            g w else 0) := by
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro w hw
    by_cases ha : network.adjacent v w <;>
      simp [ha]
  apply OscillatorState.ext
  · change
        ((Y v).p - (X v).p) +
          κ * (∑ w : V,
            if network.adjacent v w then
              (Y w).p - (X w).p else 0) =
        ((Y v).p +
          κ * (∑ w : V,
            if network.adjacent v w then
              (Y w).p else 0)) -
        ((X v).p +
          κ * (∑ w : V,
            if network.adjacent v w then
              (X w).p else 0))
    rw [hsum
      (fun w => (Y w).p)
      (fun w => (X w).p)]
    ring
  · change
        -(((Y v).q - (X v).q) +
          κ * (∑ w : V,
            if network.adjacent v w then
              (Y w).q - (X w).q else 0)) =
        -((Y v).q +
          κ * (∑ w : V,
            if network.adjacent v w then
              (Y w).q else 0)) -
        -((X v).q +
          κ * (∑ w : V,
            if network.adjacent v w then
              (X w).q else 0))
    rw [hsum
      (fun w => (Y w).q)
      (fun w => (X w).q)]
    ring

/--
The implicit midpoint equation for the symmetric
finite-network generator has at most one solution
for each initial oscillator configuration.

If two final configurations satisfy the midpoint
equation with the same initial configuration,
coupling strength, and step parameter, they are
equal.

The proof subtracts the two midpoint equations.
Linearity of the generator shows that their
difference satisfies a midpoint update starting
from the zero configuration.

The established midpoint conservation theorem
then forces the total quadratic magnitude of
the difference to vanish.

Positive definiteness of oscillator magnitude
implies equality at every network vertex.

The result holds for every real step parameter
and every real coupling coefficient.

This proves uniqueness, not existence, and
does not impose a physical time interpretation.
-/
theorem symmetric_network_midpoint_unique
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (X Y₁ Y₂ : OscillatorConfiguration V)
    (hstep₁ : ∀ v : V,
      (Y₁ v).q - (X v).q =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y₁) v).q
      ∧
      (Y₁ v).p - (X v).p =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y₁) v).p)
    (hstep₂ : ∀ v : V,
      (Y₂ v).q - (X v).q =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y₂) v).q
      ∧
      (Y₂ v).p - (X v).p =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y₂) v).p) :
    Y₁ = Y₂ := by
  classical
  let O : OscillatorConfiguration V :=
    fun _ => ⟨0, 0⟩
  let D : OscillatorConfiguration V :=
    oscillator_configuration_difference Y₁ Y₂
  let M₁ := oscillator_configuration_midpoint X Y₁
  let M₂ := oscillator_configuration_midpoint X Y₂
  have hmid :
      oscillator_configuration_midpoint O D =
        oscillator_configuration_difference M₁ M₂ := by
    funext v
    apply OscillatorState.ext <;>
      dsimp [O, D, M₁, M₂,
        oscillator_configuration_midpoint,
        oscillator_configuration_difference] <;>
      ring
  have hgen :
      symmetric_network_generator network κ
        (oscillator_configuration_midpoint O D) =
      oscillator_configuration_difference
        (symmetric_network_generator network κ M₁)
        (symmetric_network_generator network κ M₂) := by
    rw [hmid]
    exact symmetric_network_generator_difference
      network κ M₂ M₁
  have hstepD : ∀ v : V,
      (D v).q - (O v).q =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint O D) v).q
      ∧
      (D v).p - (O v).p =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint O D) v).p := by
    intro v
    obtain ⟨hq₁, hp₁⟩ := hstep₁ v
    obtain ⟨hq₂, hp₂⟩ := hstep₂ v
    have hg := congrFun hgen v
    have hgq := congrArg OscillatorState.q hg
    have hgp := congrArg OscillatorState.p hg
    constructor
    · rw [hgq]
      change
        (Y₁ v).q - (Y₂ v).q - 0 =
          h * (
            (symmetric_network_generator
              network κ M₁ v).q -
            (symmetric_network_generator
              network κ M₂ v).q)
      simp only [sub_zero]
      linear_combination hq₁ - hq₂
    · rw [hgp]
      change
        (Y₁ v).p - (Y₂ v).p - 0 =
          h * (
            (symmetric_network_generator
              network κ M₁ v).p -
            (symmetric_network_generator
              network κ M₂ v).p)
      simp only [sub_zero]
      linear_combination hp₁ - hp₂
  have hconserve :=
    symmetric_network_midpoint_conserves
      network κ h O D hstepD
  have hsum :
      (Finset.univ : Finset V).sum
        (fun v : V =>
          oscillator_magnitude_sq (D v)) = 0 := by
    simpa [O, oscillator_magnitude_sq]
      using hconserve
  have hnonneg :
      ∀ v ∈ (Finset.univ : Finset V),
        (0 : ℝ) ≤
          oscillator_magnitude_sq (D v) := by
    intro v hv
    exact oscillator_magnitude_sq_nonneg (D v)
  have hall :
      ∀ v : V,
        oscillator_magnitude_sq (D v) = 0 := by
    have hz :=
      (Finset.sum_eq_zero_iff_of_nonneg
        hnonneg).mp hsum
    intro v
    exact hz v (Finset.mem_univ v)
  funext v
  obtain ⟨hq, hp⟩ :=
    (oscillator_magnitude_sq_eq_zero_iff
      (D v)).mp (hall v)
  apply OscillatorState.ext
  · change
      (Y₁ v).q - (Y₂ v).q = 0 at hq
    exact sub_eq_zero.mp hq
  · change
      (Y₁ v).p - (Y₂ v).p = 0 at hp
    exact sub_eq_zero.mp hp

/--
Multiply every oscillator state in a configuration
by a common real scalar.

Both internal components are scaled by the same
factor at every network vertex.

This is an algebraic operation and does not
represent an evolution step.
-/
def oscillator_configuration_scale
    {V : Type*}
    (a : ℝ)
    (X : OscillatorConfiguration V) :
    OscillatorConfiguration V :=
  fun v =>
    ⟨a * (X v).q,
     a * (X v).p⟩

/--
The simultaneous finite-network generator
commutes with real scalar multiplication.

Applying the generator to a uniformly scaled
configuration gives the uniformly scaled
generator output.

The result holds for every finite network,
every real coupling coefficient, and every
real scaling factor.

Together with generator additivity, this
establishes the algebraic ingredients of
real linearity.

The theorem does not construct an evolution
map or assume physical time.
-/
theorem symmetric_network_generator_scale
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ a : ℝ)
    (X : OscillatorConfiguration V) :
    symmetric_network_generator network κ
        (oscillator_configuration_scale a X) =
      oscillator_configuration_scale a
        (symmetric_network_generator network κ X) := by
  classical
  funext v
  have hsum (f : V → ℝ) :
      (Finset.univ : Finset V).sum
        (fun w : V =>
          if network.adjacent v w then
            a * f w else 0) =
      a * (Finset.univ : Finset V).sum
        (fun w : V =>
          if network.adjacent v w then
            f w else 0) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro w hw
    by_cases ha : network.adjacent v w <;>
      simp [ha]
  apply OscillatorState.ext
  · change
        a * (X v).p +
          κ * ((Finset.univ : Finset V).sum
            (fun w : V =>
              if network.adjacent v w then
                a * (X w).p else 0)) =
        a * ((X v).p +
          κ * ((Finset.univ : Finset V).sum
            (fun w : V =>
              if network.adjacent v w then
                (X w).p else 0)))
    rw [hsum (fun w => (X w).p)]
    ring
  · change
        -(a * (X v).q +
          κ * ((Finset.univ : Finset V).sum
            (fun w : V =>
              if network.adjacent v w then
                a * (X w).q else 0))) =
        a * (-((X v).q +
          κ * ((Finset.univ : Finset V).sum
            (fun w : V =>
              if network.adjacent v w then
                (X w).q else 0))))
    rw [hsum (fun w => (X w).q)]
    ring

/--
A configuration proportional to its own image
under the symmetric finite-network generator
must be the zero configuration.

For every real scalar `a`, the equation

    X = a * G(X)

has only the zero solution since the generator
G(X) is orthogonal to X.

The proof uses the established quadratic-rate
identity and positive definiteness of the
total oscillator quadratic magnitude.

This is the key kernel-triviality result for
the operator `I - aG`.

No restriction is imposed on the scalar,
coupling coefficient, or finite network size.

The result does not yet construct an inverse
operator or an evolution map.
-/
theorem symmetric_network_generator_scaled_fixed_zero
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ a : ℝ)
    (X : OscillatorConfiguration V)
    (heq : ∀ v : V,
      (X v).q =
        a * (symmetric_network_generator
          network κ X v).q
      ∧
      (X v).p =
        a * (symmetric_network_generator
          network κ X v).p) :
    X = fun _ => ⟨0, 0⟩ := by
  classical
  have hrate :=
    symmetric_network_generator_quadratic_rate
      network κ X
  have hmag :
      (Finset.univ : Finset V).sum
        (fun v : V =>
          oscillator_magnitude_sq (X v)) = 0 := by
    calc
      _ = (Finset.univ : Finset V).sum
            (fun v : V =>
              a * (
                (X v).q *
                  (symmetric_network_generator
                    network κ X v).q +
                (X v).p *
                  (symmetric_network_generator
                    network κ X v).p)) := by
            apply Finset.sum_congr rfl
            intro v hv
            obtain ⟨hq, hp⟩ := heq v
            dsimp [oscillator_magnitude_sq]
            rw [hq, hp]
            ring
      _ = a * (Finset.univ : Finset V).sum
            (fun v : V =>
              (X v).q *
                (symmetric_network_generator
                  network κ X v).q +
              (X v).p *
                (symmetric_network_generator
                  network κ X v).p) := by
            rw [Finset.mul_sum]
      _ = 0 := by
            rw [hrate]
            ring
  have hnonneg :
      ∀ v ∈ (Finset.univ : Finset V),
        (0 : ℝ) ≤
          oscillator_magnitude_sq (X v) := by
    intro v hv
    exact oscillator_magnitude_sq_nonneg (X v)
  have hall :
      ∀ v : V,
        oscillator_magnitude_sq (X v) = 0 := by
    have hz :=
      (Finset.sum_eq_zero_iff_of_nonneg
        hnonneg).mp hmag
    intro v
    exact hz v (Finset.mem_univ v)
  funext v
  obtain ⟨hq, hp⟩ :=
    (oscillator_magnitude_sq_eq_zero_iff
      (X v)).mp (hall v)
  apply OscillatorState.ext
  · exact hq
  · exact hp

/--
The standard real inner product on the space of
oscillator configurations over a finite vertex set.

Each vertex contributes the ordinary Euclidean
inner product of its two oscillator components.

The full configuration space has two real
coordinates per vertex.

This definition introduces no physical metric
on the network or identification with energy.
-/
noncomputable def oscillator_configuration_inner
    {V : Type*} [Fintype V]
    (X Y : OscillatorConfiguration V) : ℝ := by
  classical
  exact (Finset.univ : Finset V).sum
    (fun v : V =>
      (X v).q * (Y v).q +
      (X v).p * (Y v).p)

/--
The simultaneous finite-network generator is
skew-adjoint with respect to the standard
configuration inner product.

For arbitrary configurations X and Y,

    ⟨X, G(Y)⟩ = -⟨G(X), Y⟩.

The proof applies the established quadratic-rate
identity to X, Y, and X + Y, then uses generator
additivity to isolate the cross terms.

The result holds for every finite network with
symmetric adjacency and every real coupling
coefficient.

It introduces no additional physical assumption
or continuous evolution law.
-/
theorem symmetric_network_generator_skew_adjoint
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (X Y : OscillatorConfiguration V) :
    oscillator_configuration_inner X
        (symmetric_network_generator network κ Y) =
      -oscillator_configuration_inner
        (symmetric_network_generator network κ X) Y := by
  classical
  let G := symmetric_network_generator network κ
  let S := oscillator_configuration_add X Y
  have hX :
      oscillator_configuration_inner X (G X) = 0 := by
    exact symmetric_network_generator_quadratic_rate
      network κ X
  have hY :
      oscillator_configuration_inner Y (G Y) = 0 := by
    exact symmetric_network_generator_quadratic_rate
      network κ Y
  have hS :
      oscillator_configuration_inner S (G S) = 0 := by
    exact symmetric_network_generator_quadratic_rate
      network κ S
  have hG :
      G S = oscillator_configuration_add
        (G X) (G Y) := by
    exact symmetric_network_generator_add
      network κ X Y
  have hexpand :
      oscillator_configuration_inner S (G S) =
        oscillator_configuration_inner X (G X) +
        oscillator_configuration_inner X (G Y) +
        oscillator_configuration_inner Y (G X) +
        oscillator_configuration_inner Y (G Y) := by
    rw [hG]
    simp only [oscillator_configuration_inner,
      S, oscillator_configuration_add]
    simp only [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro v hv
    ring
  have hcross :
      oscillator_configuration_inner X (G Y) +
        oscillator_configuration_inner Y (G X) = 0 := by
    rw [hexpand, hX, hY] at hS
    simpa using hS
  have hsym :
      oscillator_configuration_inner Y (G X) =
        oscillator_configuration_inner (G X) Y := by
    unfold oscillator_configuration_inner
    apply Finset.sum_congr rfl
    intro v hv
    ring
  rw [hsym] at hcross
  change
    oscillator_configuration_inner X (G Y) =
      -oscillator_configuration_inner (G X) Y
  linear_combination hcross

/--
An equivalence between oscillator configurations
and pairs of real-valued coordinate functions.

The first function records the q component at
each vertex; the second records the p component.

The equivalence is valid for arbitrary vertex
types, without requiring finiteness.

When the vertex type is finite, the coordinate
representation provides a finite-dimensional
real vector space suitable for linear algebra.

No oscillator states or physical degrees of
freedom are added or removed.
-/
def oscillator_configuration_coordinate_equiv
    (V : Type*) :
    OscillatorConfiguration V ≃
      ((V → ℝ) × (V → ℝ)) where

  toFun X :=
    (fun v => (X v).q,
     fun v => (X v).p)

  invFun qp :=
    fun v => ⟨qp.1 v, qp.2 v⟩

  left_inv X := by
    funext v
    apply OscillatorState.ext
    · rfl
    · rfl

  right_inv qp := by
    cases qp with
    | mk q p =>
        rfl

/--
The coordinate equivalence preserves pointwise
addition of oscillator configurations.

Adding two configurations and then extracting
their q and p coordinate functions gives the
same result as extracting the coordinates
first and adding the function pairs.

This establishes compatibility between the
existing configuration-addition operation
and the standard addition on the coordinate
representation.

The theorem holds for arbitrary vertex types
and requires no finiteness assumption.

Together with scalar compatibility, this
will support a real-linear representation
of the simultaneous network generator.
-/
theorem oscillator_configuration_coordinate_equiv_add
    {V : Type*}
    (X Y : OscillatorConfiguration V) :
    oscillator_configuration_coordinate_equiv V
        (oscillator_configuration_add X Y) =
      oscillator_configuration_coordinate_equiv V X +
        oscillator_configuration_coordinate_equiv V Y := by
  apply Prod.ext
  · funext v
    rfl
  · funext v
    rfl

/--
The coordinate equivalence preserves real scalar
multiplication of oscillator configurations.

Scaling both components of every oscillator state
and then extracting their coordinate functions
gives the same result as extracting the coordinate
functions first and scaling the resulting pair.

The result holds for arbitrary vertex types and
every real scalar.

Together with preservation of addition, this
establishes compatibility with the real vector
space operations of the coordinate representation.

No physical interpretation of scalar multiplication
or evolution is assumed.
-/
theorem oscillator_configuration_coordinate_equiv_scale
    {V : Type*}
    (a : ℝ)
    (X : OscillatorConfiguration V) :
    oscillator_configuration_coordinate_equiv V
        (oscillator_configuration_scale a X) =
      a • oscillator_configuration_coordinate_equiv V X := by
  apply Prod.ext
  · funext v
    rfl
  · funext v
    rfl

/--
The simultaneous finite-network generator,
represented as a real-linear endomorphism
of the coordinate-function vector space.

Oscillator configurations are identified with
pairs of real-valued functions recording their
q and p components.

The operator is transported through the
established configuration-coordinate
equivalence.

Additivity and scalar compatibility follow
from the previously proved linearity of the
network generator and the coordinate
equivalence.

No new oscillator degrees of freedom or
physical evolution law are introduced.
-/
noncomputable def symmetric_network_generator_linear
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ) :
    ((V → ℝ) × (V → ℝ)) →ₗ[ℝ]
      ((V → ℝ) × (V → ℝ)) where

  toFun z :=
    oscillator_configuration_coordinate_equiv V
      (symmetric_network_generator network κ
        ((oscillator_configuration_coordinate_equiv V).symm z))

  map_add' z₁ z₂ := by
    let E := oscillator_configuration_coordinate_equiv V
    have hback :
        E.symm (z₁ + z₂) =
          oscillator_configuration_add
            (E.symm z₁) (E.symm z₂) := by
      funext v
      apply OscillatorState.ext <;> rfl
    change
      E (symmetric_network_generator network κ
          (E.symm (z₁ + z₂))) =
        E (symmetric_network_generator network κ
          (E.symm z₁)) +
        E (symmetric_network_generator network κ
          (E.symm z₂))
    rw [hback,
      symmetric_network_generator_add,
      oscillator_configuration_coordinate_equiv_add]

  map_smul' a z := by
    let E := oscillator_configuration_coordinate_equiv V
    have hback :
        E.symm (a • z) =
          oscillator_configuration_scale a
            (E.symm z) := by
      funext v
      apply OscillatorState.ext <;> rfl
    change
      E (symmetric_network_generator network κ
          (E.symm (a • z))) =
        a • E (symmetric_network_generator network κ
          (E.symm z))
    rw [hback,
      symmetric_network_generator_scale,
      oscillator_configuration_coordinate_equiv_scale]

/--
The linear operator obtained by subtracting
a scalar multiple of the simultaneous network
generator from the identity.

For every coordinate configuration z,

    T(z) = z - a * G(z).

The scalar is arbitrary. In the implicit
midpoint equation it will be h / 2.

This definition uses the real-linear
representation of the network generator.

No invertibility or evolution property is
assumed by this definition.
-/
noncomputable def symmetric_network_midpoint_left_operator
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ a : ℝ) :
    ((V → ℝ) × (V → ℝ)) →ₗ[ℝ]
      ((V → ℝ) × (V → ℝ)) :=
  LinearMap.id -
    a • symmetric_network_generator_linear network κ

/--
The midpoint left-hand linear operator has
a trivial kernel for every real scalar.

If the operator I - aG maps a coordinate
configuration to zero, then that
configuration is zero.

The proof transports the kernel equation
back to oscillator configurations and
applies the previously established theorem
that X = aG(X) implies X = 0.

No restriction on the scalar, coupling
coefficient, or finite network size is needed.

This establishes kernel triviality,
not yet surjectivity or the existence
of a midpoint update.
-/
theorem symmetric_network_midpoint_left_kernel_zero
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ a : ℝ)
    (z : (V → ℝ) × (V → ℝ))
    (hz :
      symmetric_network_midpoint_left_operator
        network κ a z = 0) :
    z = 0 := by
  have hscaled :
      z = a •
        symmetric_network_generator_linear
          network κ z := by
    have hz' :
        z - a •
          symmetric_network_generator_linear
            network κ z = 0 := by
      simpa [symmetric_network_midpoint_left_operator]
        using hz
    exact sub_eq_zero.mp hz'
  let E := oscillator_configuration_coordinate_equiv V
  let X : OscillatorConfiguration V := E.symm z
  have hpoint : ∀ v : V,
      (X v).q =
        a * (symmetric_network_generator
          network κ X v).q
      ∧
      (X v).p =
        a * (symmetric_network_generator
          network κ X v).p := by
    intro v
    constructor
    · have hq := congrArg
        (fun t : (V → ℝ) × (V → ℝ) => t.1 v)
        hscaled
      change
        (X v).q =
          a * (symmetric_network_generator
            network κ X v).q at hq
      exact hq
    · have hp := congrArg
        (fun t : (V → ℝ) × (V → ℝ) => t.2 v)
        hscaled
      change
        (X v).p =
          a * (symmetric_network_generator
            network κ X v).p at hp
      exact hp
  have hzero :
      X = fun _ => ⟨0, 0⟩ :=
    symmetric_network_generator_scaled_fixed_zero
      network κ a X hpoint
  have hcoord := congrArg E hzero
  change z = (0 : (V → ℝ) × (V → ℝ))
    at hcoord
  exact hcoord

/--
The midpoint left-hand operator is injective
for every real scalar and coupling strength.

The operator is defined by

    T = I - aG

where G is the simultaneous finite-network
generator represented as a real-linear map.

If two configurations have the same image
under T, linearity implies that their
difference belongs to the kernel of T.

The established trivial-kernel theorem then
forces the two configurations to be equal.

The result holds for every finite oscillator
network with symmetric adjacency.

This establishes injectivity, but does not
yet prove surjectivity or construct the
implicit midpoint evolution.
-/
theorem symmetric_network_midpoint_left_injective
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ a : ℝ) :
    Function.Injective
      (symmetric_network_midpoint_left_operator
        network κ a) := by
  intro z₁ z₂ h
  have hzero :
      symmetric_network_midpoint_left_operator
        network κ a (z₁ - z₂) = 0 := by
    rw [map_sub, h, sub_self]
  have hdiff :
      z₁ - z₂ = 0 :=
    symmetric_network_midpoint_left_kernel_zero
      network κ a (z₁ - z₂) hzero
  exact sub_eq_zero.mp hdiff

/--
The midpoint left-hand operator is surjective
for every real scalar and coupling strength.

The operator is I - aG, where G is the
simultaneous finite-network generator
represented as a real-linear endomorphism.

The coordinate configuration space is
finite-dimensional because the vertex type
is finite.

The previously established injectivity theorem,
together with the finite-dimensional equivalence
of injectivity and surjectivity for linear
endomorphisms, establishes surjectivity.

No restrictions on the scalar, coupling
strength, or finite network topology are
required.

This establishes solvability of the
corresponding linear equation, but does
not yet construct the midpoint evolution.
-/
theorem symmetric_network_midpoint_left_surjective
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ a : ℝ) :
    Function.Surjective
      (symmetric_network_midpoint_left_operator
        network κ a) := by
  exact
    (LinearMap.injective_iff_surjective
      (f := symmetric_network_midpoint_left_operator
        network κ a)).mp
      (symmetric_network_midpoint_left_injective
        network κ a)

/--
The midpoint left-hand operator, packaged as
an invertible real-linear equivalence.

For every finite oscillator network, coupling
strength `κ`, and real scalar `a`, the operator

    I - aG

is bijective.

The construction uses the previously established
injectivity and surjectivity theorems.

Its inverse is a real-linear transformation
defined on the entire coordinate configuration
space.

No physical evolution law, propagation speed,
or locality property of the inverse is assumed.
-/
noncomputable def symmetric_network_midpoint_left_equiv
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ a : ℝ) :
    ((V → ℝ) × (V → ℝ)) ≃ₗ[ℝ]
      ((V → ℝ) × (V → ℝ)) :=
  LinearEquiv.ofBijective
    (symmetric_network_midpoint_left_operator
      network κ a)
    ⟨symmetric_network_midpoint_left_injective
       network κ a,
     symmetric_network_midpoint_left_surjective
       network κ a⟩

/--
The finite implicit-midpoint update for a
symmetric oscillator network.

The initial oscillator configuration is
transported to the real coordinate space.

The update applies the inverse of

    I - (h / 2) * G

to the result of applying

    I + (h / 2) * G

to the initial coordinate configuration.

The resulting coordinates are transported
back to oscillator states.

The inverse exists for every real step
parameter and coupling strength, by the
established linear-equivalence theorem.

This definition constructs a unique candidate
final configuration. Verification that it
satisfies the midpoint equation and conserves
total quadratic magnitude is separate.

The step parameter is not yet identified
with physical elapsed time.
-/
noncomputable def symmetric_network_midpoint_update
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (X : OscillatorConfiguration V) :
    OscillatorConfiguration V :=
  let E := oscillator_configuration_coordinate_equiv V
  let z := E X
  let G := symmetric_network_generator_linear network κ
  E.symm
    ((symmetric_network_midpoint_left_equiv
        network κ (h / 2)).symm
      (z + (h / 2) • G z))

/--
The constructed finite-network midpoint update
satisfies the midpoint equation in the real
coordinate vector space.

The initial and final configurations are
transported through the established coordinate
equivalence.

The proof uses the defining inverse property
of the midpoint left-hand linear equivalence
and rearranges the resulting equation.

This establishes the coordinate midpoint
identity for every finite symmetric network,
real coupling coefficient, and real step
parameter.

The componentwise oscillator midpoint equation
will be established separately.

No physical time or finite propagation speed
is assumed.
-/
theorem symmetric_network_midpoint_update_coordinate_identity
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (X : OscillatorConfiguration V) :
    let E := oscillator_configuration_coordinate_equiv V
    let G := symmetric_network_generator_linear network κ
    let z := E X
    let w := E (symmetric_network_midpoint_update
      network κ h X)
    w - z = (h / 2) • (G z + G w) := by
  classical
  let E := oscillator_configuration_coordinate_equiv V
  let G := symmetric_network_generator_linear network κ
  let z := E X
  let w := E (symmetric_network_midpoint_update
    network κ h X)
  let T := symmetric_network_midpoint_left_equiv
    network κ (h / 2)
  change w - z = (h / 2) • (G z + G w)
  have hw :
      w = T.symm (z + (h / 2) • G z) := by
    change
      E (E.symm (T.symm (z + (h / 2) • G z))) =
        T.symm (z + (h / 2) • G z)
    exact E.apply_symm_apply _
  have hT :
      T w = z + (h / 2) • G z := by
    rw [hw]
    exact T.apply_symm_apply _
  have hoperator :
      w - (h / 2) • G w =
        z + (h / 2) • G z := by
    change
      w - (h / 2) • G w =
        z + (h / 2) • G z at hT
    exact hT
  calc
    w - z =
        (w - (h / 2) • G w - z) +
          (h / 2) • G w := by
      abel
    _ = (h / 2) • G z +
          (h / 2) • G w := by
      rw [hoperator]
      abel
    _ = (h / 2) • (G z + G w) := by
      rw [smul_add]

/--
The constructed finite-network midpoint update
satisfies the implicit midpoint equation at
every oscillator vertex.

Both q and p components obey the equation

    Y - X = h * G((X + Y) / 2),

where Y is the constructed midpoint update.

The proof transports the established coordinate
midpoint identity back to oscillator states,
using linearity of the coordinate generator
and compatibility of the coordinate equivalence
with midpoint formation.

The result holds for every finite symmetric
network, every real coupling coefficient,
every real step parameter, and every initial
configuration.

Together with the existing uniqueness and
conservation theorems, this establishes the
defining equation for the constructed evolution.

No physical time or propagation speed is assumed.
-/
theorem symmetric_network_midpoint_update_satisfies
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (X : OscillatorConfiguration V) :
    let Y :=
      symmetric_network_midpoint_update
        network κ h X
    ∀ v : V,
      (Y v).q - (X v).q =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y) v).q
      ∧
      (Y v).p - (X v).p =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y) v).p := by
  classical
  let E := oscillator_configuration_coordinate_equiv V
  let G := symmetric_network_generator_linear network κ
  let Y := symmetric_network_midpoint_update network κ h X
  have hmid :
      E (oscillator_configuration_midpoint X Y) =
        (1 / 2 : ℝ) • (E X + E Y) := by
    apply Prod.ext
    · funext v
      change
        ((X v).q + (Y v).q) / 2 =
          (1 / 2 : ℝ) * ((X v).q + (Y v).q)
      ring
    · funext v
      change
        ((X v).p + (Y v).p) / 2 =
          (1 / 2 : ℝ) * ((X v).p + (Y v).p)
      ring
  have hGmid :
      G (E (oscillator_configuration_midpoint X Y)) =
        (1 / 2 : ℝ) • (G (E X) + G (E Y)) := by
    rw [hmid, map_smul, map_add]
  have hcoordinate :
      E Y - E X =
        h • G (E (oscillator_configuration_midpoint X Y)) := by
    calc
      E Y - E X =
          (h / 2) • (G (E X) + G (E Y)) := by
        exact
          symmetric_network_midpoint_update_coordinate_identity
            network κ h X
      _ = h • ((1 / 2 : ℝ) •
            (G (E X) + G (E Y))) := by
        have hscalar :
            h / 2 = h * (1 / 2 : ℝ) := by
          ring
        rw [smul_smul, ← hscalar]
      _ = h • G
            (E (oscillator_configuration_midpoint X Y)) := by
        rw [hGmid]
  intro Y' v
  constructor
  · have hq := congrArg
        (fun z : (V → ℝ) × (V → ℝ) => z.1 v)
        hcoordinate
    change
      (Y v).q - (X v).q =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y) v).q
      at hq
    exact hq
  · have hp := congrArg
        (fun z : (V → ℝ) × (V → ℝ) => z.2 v)
        hcoordinate
    change
      (Y v).p - (X v).p =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y) v).p
      at hp
    exact hp

/--
The constructed finite-network midpoint update
preserves the total quadratic oscillator magnitude.

For every finite symmetric oscillator network,
every real coupling coefficient, every real step
parameter, and every initial configuration,
the sum of q² + p² over all vertices is exactly
the same before and after the update.

The proof applies the previously established
midpoint conservation theorem to the constructed
update, using the verified theorem that the
update satisfies the midpoint equation at
every vertex.

No step-size restriction, approximation,
or assumption about physical time is required.

This establishes unconditional exact conservation
for the constructed finite evolution.
-/
theorem symmetric_network_midpoint_update_conserves
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (X : OscillatorConfiguration V) :
    (∑ v : V,
      oscillator_magnitude_sq
        (symmetric_network_midpoint_update
          network κ h X v)) =
    ∑ v : V, oscillator_magnitude_sq (X v) := by
  classical
  exact symmetric_network_midpoint_conserves
    network κ h X
    (symmetric_network_midpoint_update
      network κ h X)
    (symmetric_network_midpoint_update_satisfies
      network κ h X)

/--
A zero-sized midpoint update leaves every oscillator
configuration unchanged.

This follows from the established coordinate
midpoint identity: when the step parameter is zero,
the difference between the final and initial
coordinate configurations vanishes.

The result holds for every finite symmetric
network and every real coupling coefficient.

The zero-step identity does not assign a physical
interpretation to the evolution parameter.
-/
theorem symmetric_network_midpoint_update_zero
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (X : OscillatorConfiguration V) :
    symmetric_network_midpoint_update
      network κ 0 X = X := by
  have h :=
    symmetric_network_midpoint_update_coordinate_identity
      network κ 0 X
  dsimp only at h
  simp only [zero_div, zero_smul] at h
  exact
    (oscillator_configuration_coordinate_equiv V).injective
      (sub_eq_zero.mp h)

end StandingWave
