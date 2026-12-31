/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Generator.NetworkGenerator

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Locality and bounds for generator powers

Each application of the simultaneous generator can extend dependence
by at most one adjacency edge. The index of a power counts applications
of the generator and has no assigned physical duration.

Let Δ be the maximum number of neighbors and K = 1 + |κ| Δ.
Symmetry allows the adjacency sums to be counted by source vertex,
giving the global estimate ‖Gⁿ X‖₁ ≤ Kⁿ ‖X‖₁.

A polynomial through degree N therefore has two useful bounds.
Its value at a target depends only on inputs within N edges, and its
magnitude can be estimated by summing bounds for individual powers.
All coefficients are arbitrary real numbers.

The generator also commutes with sums of configuration series whenever
both coordinate series have specified sums at every vertex. This result
applies independently of the coefficient sequence or evolution law.
-/

namespace StandingWave

section GeneratorPathLength

/-- Apply the generator n times, starting with the identity at order zero. -/
noncomputable def generatorIter
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ) :
    ℕ → OscillatorConfiguration V →
      OscillatorConfiguration V
  | 0, X => X
  | n + 1, X =>
      symmetric_network_generator network κ
        (generatorIter network κ n X)

/-- Reachability in at most n edges. A step may stay at the same vertex
or follow an adjacency edge. -/
inductive ReachWithin
    {V : Type*}
    (network : OscillatorNetwork V) :
    ℕ → V → V → Prop where

  | zero (v : V) :
      ReachWithin network 0 v v
  | stay {n : ℕ} {v w : V} :
      ReachWithin network n v w →
      ReachWithin network (n + 1) v w
  | edge {n : ℕ} {v w u : V} :
      network.adjacent v w →
      ReachWithin network n w u →
      ReachWithin network (n + 1) v u

/-- Configurations agreeing within n edges of a vertex have equal nth
generator iterates there. -/
theorem generatorIter_locality
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (n : ℕ)
    (X Y : OscillatorConfiguration V) :
    ∀ v : V,
      (∀ w : V,
        ReachWithin network n v w →
          X w = Y w) →
      generatorIter network κ n X v =
        generatorIter network κ n Y v := by
  classical
  induction n with
  | zero =>
      intro v hagree
      change X v = Y v
      exact hagree v (ReachWithin.zero v)
  | succ n ih =>
      intro v hagree
      have hnear (w : V)
          (hw : w = v ∨ network.adjacent v w) :
          generatorIter network κ n X w =
            generatorIter network κ n Y w := by
        apply ih w
        intro u hu
        rcases hw with hw | hw
        · subst w
          exact hagree u (ReachWithin.stay hu)
        · exact hagree u (ReachWithin.edge hw hu)
      have hself :=
        hnear v (Or.inl rfl)
      have hp :=
        congrArg OscillatorState.p hself
      have hq :=
        congrArg OscillatorState.q hself
      have hsumP :
          (∑ w : V,
            if network.adjacent v w then
              (generatorIter network κ n X w).p
            else 0) =
          (∑ w : V,
            if network.adjacent v w then
              (generatorIter network κ n Y w).p
            else 0) := by
        apply Finset.sum_congr rfl
        intro w _
        by_cases hvw : network.adjacent v w
        · simpa [hvw] using
            congrArg OscillatorState.p
            (hnear w (Or.inr hvw))
        · simp [hvw]
      have hsumQ :
          (∑ w : V,
            if network.adjacent v w then
              (generatorIter network κ n X w).q
            else 0) =
          (∑ w : V,
            if network.adjacent v w then
              (generatorIter network κ n Y w).q
            else 0) := by
        apply Finset.sum_congr rfl
        intro w _
        by_cases hvw : network.adjacent v w
        · simpa [hvw] using
            congrArg OscillatorState.q
            (hnear w (Or.inr hvw))
        · simp [hvw]
      change
        symmetric_network_generator network κ
          (generatorIter network κ n X) v =
        symmetric_network_generator network κ
          (generatorIter network κ n Y) v
      apply OscillatorState.ext
      · change
          (generatorIter network κ n X v).p +
            κ * (∑ w : V,
              if network.adjacent v w then
                (generatorIter network κ n X w).p
              else 0) =
          (generatorIter network κ n Y v).p +
            κ * (∑ w : V,
              if network.adjacent v w then
                (generatorIter network κ n Y w).p
              else 0)
        rw [hp, hsumP]
      · change
          -((generatorIter network κ n X v).q +
            κ * (∑ w : V,
              if network.adjacent v w then
                (generatorIter network κ n X w).q
              else 0)) =
          -((generatorIter network κ n Y v).q +
            κ * (∑ w : V,
              if network.adjacent v w then
                (generatorIter network κ n Y w).q
              else 0))
        rw [hq, hsumQ]

/-- Every generator power preserves the zero configuration. -/
theorem generatorIter_zero
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (n : ℕ) :
    generatorIter network κ n
      (fun _ => (⟨0, 0⟩ : OscillatorState)) =
    (fun _ => (⟨0, 0⟩ : OscillatorState)) := by
  classical
  induction n with
  | zero =>
      rfl
  | succ n ih =>
      change
        symmetric_network_generator network κ
          (generatorIter network κ n
            (fun _ => (⟨0, 0⟩ : OscillatorState))) =
          (fun _ => (⟨0, 0⟩ : OscillatorState))
      rw [ih]
      funext v
      apply OscillatorState.ext <;>
        simp [symmetric_network_generator]

/-- If the input vanishes throughout the n-step neighborhood of a vertex,
the nth generator iterate vanishes there. -/
theorem generatorIter_zero_outside_reach
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (n : ℕ)
    (X : OscillatorConfiguration V)
    (v : V)
    (hzero : ∀ w : V,
      ReachWithin network n v w →
        X w = (⟨0, 0⟩ : OscillatorState)) :
    generatorIter network κ n X v =
      (⟨0, 0⟩ : OscillatorState) := by
  calc
    generatorIter network κ n X v =
        generatorIter network κ n
          (fun _ => (⟨0, 0⟩ : OscillatorState)) v := by
      exact generatorIter_locality
        network κ n X
        (fun _ => (⟨0, 0⟩ : OscillatorState))
        v hzero
    _ = (⟨0, 0⟩ : OscillatorState) := by
      rw [generatorIter_zero network κ n]

/-- A change confined to one source leaves the nth iterate at a target
unchanged when the source is beyond n edges. The background is arbitrary. -/
theorem generatorIter_no_influence_before_reach
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (n : ℕ)
    (X Y : OscillatorConfiguration V)
    (source target : V)
    (hlocalized :
      ∀ w : V, w ≠ source → X w = Y w)
    (hfar :
      ¬ ReachWithin network n target source) :
    generatorIter network κ n X target =
      generatorIter network κ n Y target := by
  apply generatorIter_locality
    network κ n X Y target
  intro w hw
  apply hlocalized w
  intro heq
  subst w
  exact hfar hw

end GeneratorPathLength

section AdjacencyBounds

/-- Count the neighbors of a vertex, counting self-adjacency once. -/
noncomputable def networkNeighborCount
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (v : V) : ℕ := by
  classical
  exact
    (Finset.univ.filter
      (fun w : V => network.adjacent v w)).card

/-- The largest neighbor count, with value zero for an empty vertex type. -/
noncomputable def networkMaxNeighborCount
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V) : ℕ := by
  classical
  exact
    (Finset.univ : Finset V).sup
      (networkNeighborCount network)

/-- Every neighbor count is bounded by the network maximum. -/
theorem networkNeighborCount_le_max
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (v : V) :
    networkNeighborCount network v ≤
      networkMaxNeighborCount network := by
  classical
  unfold networkMaxNeighborCount
  exact Finset.le_sup
    (f := networkNeighborCount network)
    (Finset.mem_univ v)

/-- Sum a real function over the neighbors of a vertex. An isolated vertex
has sum zero. A self-adjacent vertex contributes once. -/
noncomputable def networkNeighborSum
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (v : V)
    (f : V → ℝ) : ℝ := by
  classical
  exact ((Finset.univ : Finset V).filter
    (fun w => network.adjacent v w)).sum f

/-- A common upper bound on neighbor contributions gives a bound on their sum. -/
theorem networkNeighborSum_le_count_mul
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (v : V)
    (f : V → ℝ)
    (C : ℝ)
    (hf : ∀ w, network.adjacent v w → f w ≤ C) :
    networkNeighborSum network v f ≤
      (networkNeighborCount network v : ℝ) * C := by
  classical
  unfold networkNeighborSum networkNeighborCount
  apply le_trans
    (Finset.sum_le_sum (fun w hw =>
      hf w (Finset.mem_filter.mp hw).2))
  simp

/-- The absolute value of a neighbor sum is bounded by the sum of absolute values. -/
theorem networkNeighborSum_abs_le
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (v : V)
    (f : V → ℝ) :
    |networkNeighborSum network v f| ≤
      networkNeighborSum network v
        (fun w => |f w|) := by
  classical
  unfold networkNeighborSum
  exact Finset.abs_sum_le_sum_abs _ _

/-- By symmetry, summing over all targets counts each source contribution
once for each of its neighbors. -/
theorem networkNeighborSum_sum_eq
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (f : V → ℝ) :
    (∑ v : V, networkNeighborSum network v f) =
      ∑ w : V,
        (networkNeighborCount network w : ℝ) * f w := by
  classical
  unfold networkNeighborSum networkNeighborCount
  simp only [Finset.sum_filter]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro w _
  calc
    (∑ v : V,
      if network.adjacent v w then f w else 0) =
        ∑ v : V,
          if network.adjacent w v then f w else 0 := by
            apply Finset.sum_congr rfl
            intro v _
            have hsymm :
                network.adjacent v w ↔
                  network.adjacent w v :=
              ⟨network.symmetric v w,
               network.symmetric w v⟩
            simp only [hsymm]
    _ = _ := by
      rw [← Finset.sum_filter]
      simp [Finset.sum_const, nsmul_eq_mul]

/-- For nonnegative inputs, the maximum neighbor count bounds the factor
by which adjacency summation can increase the total. -/
theorem networkNeighborSum_sum_le_max_mul
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (f : V → ℝ)
    (hf : ∀ w, 0 ≤ f w) :
    (∑ v : V, networkNeighborSum network v f) ≤
      (networkMaxNeighborCount network : ℝ) *
        ∑ w : V, f w := by
  rw [networkNeighborSum_sum_eq, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro w _
  apply mul_le_mul_of_nonneg_right _ (hf w)
  exact_mod_cast networkNeighborCount_le_max network w

/-- The adjacency operator has L1 bound Δ for arbitrary signed inputs. -/
theorem networkNeighborSum_L1_le
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (f : V → ℝ) :
    (∑ v : V, |networkNeighborSum network v f|) ≤
      (networkMaxNeighborCount network : ℝ) *
        ∑ w : V, |f w| := by
  calc
    (∑ v : V, |networkNeighborSum network v f|) ≤
        ∑ v : V, networkNeighborSum network v
          (fun w => |f w|) := by
      apply Finset.sum_le_sum
      intro v _
      exact networkNeighborSum_abs_le network v f
    _ ≤ (networkMaxNeighborCount network : ℝ) *
          ∑ w : V, |f w| := by
      exact networkNeighborSum_sum_le_max_mul
        network (fun w => |f w|)
        (fun w => abs_nonneg (f w))

/-- The identity plus κ times the adjacency operator has L1 bound 1 + |κ| Δ. -/
theorem coupledNeighborSum_L1_le
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (f : V → ℝ) :
    (∑ v : V,
      |f v + κ * networkNeighborSum network v f|) ≤
      (1 + |κ| * (networkMaxNeighborCount network : ℝ)) *
        ∑ v : V, |f v| := by
  calc
    (∑ v : V,
      |f v + κ * networkNeighborSum network v f|) ≤
        ∑ v : V, (|f v| +
          |κ| * |networkNeighborSum network v f|) := by
      apply Finset.sum_le_sum
      intro v _
      rw [← abs_mul]
      exact abs_add_le _ _
    _ = (∑ v : V, |f v|) +
          |κ| * ∑ v : V,
            |networkNeighborSum network v f| := by
      rw [Finset.sum_add_distrib, Finset.mul_sum]
    _ ≤ (∑ v : V, |f v|) +
          |κ| * ((networkMaxNeighborCount network : ℝ) *
            ∑ v : V, |f v|) := by
      exact add_le_add_right
        (mul_le_mul_of_nonneg_left
          (networkNeighborSum_L1_le network f)
          (abs_nonneg κ)) _
    _ = (1 + |κ| *
          (networkMaxNeighborCount network : ℝ)) *
            ∑ v : V, |f v| := by
      ring

end AdjacencyBounds

section GeneratorMagnitudeBounds

/-- The simultaneous generator has the same L1 bound as the coupled
adjacency operator, since exchanging coordinates and signs preserves L1. -/
theorem symmetric_network_generator_L1_le
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (X : OscillatorConfiguration V) :
    configurationL1
        (symmetric_network_generator network κ X) ≤
      (1 + |κ| *
        (networkMaxNeighborCount network : ℝ)) *
          configurationL1 X := by
  classical
  have hp :=
    coupledNeighborSum_L1_le network κ
      (fun v => (X v).p)
  have hq :=
    coupledNeighborSum_L1_le network κ
      (fun v => (X v).q)
  have h := add_le_add hp hq
  rw [← mul_add,
      add_comm (∑ v : V, |(X v).p|)
        (∑ v : V, |(X v).q|)] at h
  simpa only [
    configurationL1,
    symmetric_network_generator,
    networkNeighborSum,
    Finset.sum_filter,
    Finset.sum_add_distrib,
    abs_neg
  ] using h

/-- Iterating the generator n times raises its L1 bound to the nth power. -/
theorem generatorIter_L1_le
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (n : ℕ)
    (X : OscillatorConfiguration V) :
    configurationL1
        (generatorIter network κ n X) ≤
      (1 + |κ| *
        (networkMaxNeighborCount network : ℝ)) ^ n *
          configurationL1 X := by
  induction n with
  | zero =>
      simp [generatorIter]
  | succ n ih =>
      rw [generatorIter, pow_succ', mul_assoc]
      apply le_trans
        (symmetric_network_generator_L1_le
          network κ (generatorIter network κ n X))
      exact mul_le_mul_of_nonneg_left ih (by positivity)

/-- The global bound for the nth iterate also bounds each vertex contribution. -/
theorem generatorIter_vertex_L1_le
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (n : ℕ)
    (X : OscillatorConfiguration V)
    (v : V) :
    |(generatorIter network κ n X v).q| +
      |(generatorIter network κ n X v).p| ≤
        (1 + |κ| *
          (networkMaxNeighborCount network : ℝ)) ^ n *
            configurationL1 X := by
  exact le_trans
    (configuration_vertex_le_L1
      (generatorIter network κ n X) v)
    (generatorIter_L1_le network κ n X)

open scoped Classical in
/-- For a single possible source, the target contribution vanishes outside
structural reach. Reachability alone does not guarantee a nonzero value. -/
theorem generatorIter_vertex_L1_le_of_single_source
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (n : ℕ)
    (X : OscillatorConfiguration V)
    (source target : V)
    (hsupport : ∀ w, w ≠ source →
      X w = { q := 0, p := 0 }) :
    |(generatorIter network κ n X target).q| +
      |(generatorIter network κ n X target).p| ≤
        if ReachWithin network n target source then
          (1 + |κ| *
            (networkMaxNeighborCount network : ℝ)) ^ n *
              configurationL1 X
        else 0 := by
  by_cases hreach :
      ReachWithin network n target source
  · rw [ite_eq_left hreach]
    exact generatorIter_vertex_L1_le
      network κ n X target
  · rw [ite_eq_right hreach]
    have hzero :
        generatorIter network κ n X target =
          { q := 0, p := 0 } := by
      apply generatorIter_zero_outside_reach
      intro w hw
      apply hsupport
      intro heq
      subst w
      exact hreach hw
    simp [hzero]

/-- A scalar weight multiplies the global iterate bound by its absolute value. -/
theorem scaledGeneratorIter_L1_le
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ a : ℝ)
    (n : ℕ)
    (X : OscillatorConfiguration V) :
    configurationL1
      (oscillator_configuration_scale a
        (generatorIter network κ n X)) ≤
      |a| *
        ((1 + |κ| *
          (networkMaxNeighborCount network : ℝ)) ^ n *
            configurationL1 X) := by
  rw [configurationL1_scale]
  exact mul_le_mul_of_nonneg_left
    (generatorIter_L1_le network κ n X)
    (abs_nonneg a)

end GeneratorMagnitudeBounds

section FiniteGeneratorExpansions

/-- Sum the weighted generator powers from zero through N, inclusive,
independently in each coordinate. -/
noncomputable def finiteGeneratorExpansion
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (a : ℕ → ℝ)
    (N : ℕ)
    (X : OscillatorConfiguration V) :
    OscillatorConfiguration V :=
  fun v =>
    ⟨∑ n ∈ Finset.range (N + 1),
       a n * (generatorIter network κ n X v).q,
     ∑ n ∈ Finset.range (N + 1),
       a n * (generatorIter network κ n X v).p⟩

/-- Bound a single weighted term at a vertex using the absolute coefficient. -/
theorem weightedGeneratorIter_vertex_L1_le
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (a : ℕ → ℝ)
    (n : ℕ)
    (X : OscillatorConfiguration V)
    (v : V) :
    |a n * (generatorIter network κ n X v).q| +
      |a n * (generatorIter network κ n X v).p| ≤
        |a n| *
          ((1 + |κ| *
            (networkMaxNeighborCount network : ℝ)) ^ n *
              configurationL1 X) := by
  rw [abs_mul, abs_mul, ← mul_add]
  exact mul_le_mul_of_nonneg_left
    (generatorIter_vertex_L1_le network κ n X v)
    (abs_nonneg (a n))

/-- Bound the vertex magnitude of a polynomial by summing its termwise bounds. -/
theorem finiteGeneratorExpansion_vertex_L1_le
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (a : ℕ → ℝ)
    (N : ℕ)
    (X : OscillatorConfiguration V)
    (v : V) :
    |(finiteGeneratorExpansion network κ a N X v).q| +
      |(finiteGeneratorExpansion network κ a N X v).p| ≤
        ∑ n ∈ Finset.range (N + 1),
          |a n| *
            ((1 + |κ| *
              (networkMaxNeighborCount network : ℝ)) ^ n *
                configurationL1 X) := by
  let f : ℕ → ℝ :=
    fun n => a n * (generatorIter network κ n X v).q
  let g : ℕ → ℝ :=
    fun n => a n * (generatorIter network κ n X v).p
  let S := Finset.range (N + 1)
  change
    |∑ n ∈ S, f n| + |∑ n ∈ S, g n| ≤ _
  calc
    |∑ n ∈ S, f n| + |∑ n ∈ S, g n| ≤
        (∑ n ∈ S, |f n|) +
          (∑ n ∈ S, |g n|) := by
      exact add_le_add
        (Finset.abs_sum_le_sum_abs _ _)
        (Finset.abs_sum_le_sum_abs _ _)
    _ = ∑ n ∈ S, (|f n| + |g n|) := by
      rw [Finset.sum_add_distrib]
    _ ≤ _ := by
      apply Finset.sum_le_sum
      intro n _
      exact weightedGeneratorIter_vertex_L1_le
        network κ a n X v

/-- With a single possible source beyond the reach of every power below d,
zeroing those coefficients leaves the target value unchanged. -/
theorem finiteGeneratorExpansion_eq_of_zero_below_reach
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (a : ℕ → ℝ)
    (N d : ℕ)
    (X : OscillatorConfiguration V)
    (source target : V)
    (hsupport : ∀ w, w ≠ source →
      X w = { q := 0, p := 0 })
    (hfar : ∀ n : ℕ, n < d →
      ¬ ReachWithin network n target source) :
    finiteGeneratorExpansion network κ a N X target =
      finiteGeneratorExpansion network κ
        (fun n => if d ≤ n then a n else 0)
        N X target := by
  have hzero (n : ℕ) (hn : n < d) :
      generatorIter network κ n X target =
        { q := 0, p := 0 } := by
    apply generatorIter_zero_outside_reach
    intro w hw
    apply hsupport
    intro heq
    subst w
    exact hfar n hn hw
  unfold finiteGeneratorExpansion
  congr 1
  · apply Finset.sum_congr rfl
    intro n _
    by_cases hn : d ≤ n
    · simp [hn]
    · simp [hn, hzero n (lt_of_not_ge hn)]
  · apply Finset.sum_congr rfl
    intro n _
    by_cases hn : d ≤ n
    · simp [hn]
    · simp [hn, hzero n (lt_of_not_ge hn)]

/-- Only powers at least d contribute to the bound when the single possible
source is unreachable in fewer than d steps. The sum is empty for d > N. -/
theorem finiteGeneratorExpansion_vertex_L1_tail_le
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (a : ℕ → ℝ)
    (N d : ℕ)
    (X : OscillatorConfiguration V)
    (source target : V)
    (hsupport : ∀ w, w ≠ source →
      X w = { q := 0, p := 0 })
    (hfar : ∀ n : ℕ, n < d →
      ¬ ReachWithin network n target source) :
    |(finiteGeneratorExpansion network κ a N X target).q| +
      |(finiteGeneratorExpansion network κ a N X target).p| ≤
        ∑ n ∈ (Finset.range (N + 1)).filter
          (fun n => d ≤ n),
          |a n| *
            ((1 + |κ| *
              (networkMaxNeighborCount network : ℝ)) ^ n *
                configurationL1 X) := by
  rw [finiteGeneratorExpansion_eq_of_zero_below_reach
    network κ a N d X source target hsupport hfar]
  apply le_trans
    (finiteGeneratorExpansion_vertex_L1_le
      network κ (fun n => if d ≤ n then a n else 0)
        N X target)
  rw [Finset.sum_filter]
  apply Finset.sum_le_sum
  intro n _
  by_cases hn : d ≤ n
  · simp [hn]
  · simp [hn]

/-- A polynomial through degree N vanishes at the target if its single possible
source lies beyond the reach of every included power. -/
theorem finiteGeneratorExpansion_zero_outside_reach
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (a : ℕ → ℝ)
    (N : ℕ)
    (X : OscillatorConfiguration V)
    (source target : V)
    (hsupport : ∀ w, w ≠ source →
      X w = { q := 0, p := 0 })
    (hfar : ∀ n : ℕ, n ≤ N →
      ¬ ReachWithin network n target source) :
    finiteGeneratorExpansion network κ a N X target =
      { q := 0, p := 0 } := by
  rw [finiteGeneratorExpansion_eq_of_zero_below_reach
    network κ a N (N + 1) X source target hsupport
      (fun n hn => hfar n (by omega))]
  unfold finiteGeneratorExpansion
  congr 1
  · apply Finset.sum_eq_zero
    intro n hn
    have hlt := Finset.mem_range.mp hn
    simp [Nat.not_le_of_lt hlt]
  · apply Finset.sum_eq_zero
    intro n hn
    have hlt := Finset.mem_range.mp hn
    simp [Nat.not_le_of_lt hlt]

end FiniteGeneratorExpansions

section FiniteExpansionDifferences

/-- Subtracting two partial sums leaves exactly the terms of orders N + 1 through M. -/
private theorem finite_sum_sub_eq_tail
    (f : ℕ → ℝ)
    (M N : ℕ)
    (hNM : N ≤ M) :
    (∑ n ∈ Finset.range (M + 1), f n) -
      (∑ n ∈ Finset.range (N + 1), f n) =
    ∑ n ∈ (Finset.range (M + 1)).filter
      (fun n => N + 1 ≤ n), f n := by
  have hsub :
      Finset.range (N + 1) ⊆
        Finset.range (M + 1) :=
    Finset.range_mono (Nat.succ_le_succ hNM)
  have hset :
      (Finset.range (M + 1)).filter
        (fun n => N + 1 ≤ n) =
      Finset.range (M + 1) \
        Finset.range (N + 1) := by
    ext n
    simp only [Finset.mem_filter, Finset.mem_range,
      Finset.mem_sdiff]
    omega
  rw [hset]
  exact sub_eq_iff_eq_add.mpr
    (Finset.sum_sdiff hsub).symm

/-- The global L1 difference of two truncations is bounded by the sum of the
weighted iterate magnitudes over the omitted orders. -/
theorem finiteGeneratorExpansion_sub_L1_le
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (a : ℕ → ℝ)
    (M N : ℕ)
    (X : OscillatorConfiguration V)
    (hNM : N ≤ M) :
    configurationL1 (V := V)
      (fun v =>
        { q :=
            (finiteGeneratorExpansion
              network κ a M X v).q -
            (finiteGeneratorExpansion
              network κ a N X v).q
          p :=
            (finiteGeneratorExpansion
              network κ a M X v).p -
            (finiteGeneratorExpansion
              network κ a N X v).p }) ≤
      ∑ n ∈ (Finset.range (M + 1)).filter
        (fun n => N + 1 ≤ n),
        configurationL1
          (oscillator_configuration_scale (a n)
            (generatorIter network κ n X)) := by
  simpa only [
    finiteGeneratorExpansion,
    oscillator_configuration_scale,
    finite_sum_sub_eq_tail _ M N hNM
  ] using
    (configurationL1_finite_sum_le
      ((Finset.range (M + 1)).filter
        (fun n => N + 1 ≤ n))
      (fun n =>
        oscillator_configuration_scale (a n)
          (generatorIter network κ n X)))

end FiniteExpansionDifferences

section GeneratorSummation

/-- A finite sum of real series with specified sums has the corresponding
sum of their limits. The supplied HasSum hypotheses suffice. -/
private theorem finite_sum_hasSum
    {V : Type*}
    (S : Finset V)
    (f : ℕ → V → ℝ)
    (L : V → ℝ)
    (hs : ∀ v : V,
      HasSum (fun n : ℕ => f n v) (L v)) :
    HasSum
      (fun n : ℕ => ∑ v ∈ S, f n v)
      (∑ v ∈ S, L v) := by
  classical
  induction S using Finset.induction_on with
  | empty =>
      simp
  | @insert v S hv ih =>
      simp only [Finset.sum_insert hv]
      exact (hs v).add ih

/-- Finite adjacency summation commutes with the given coordinate series. -/
private theorem networkNeighborSum_hasSum
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (v : V)
    (f : ℕ → V → ℝ)
    (L : V → ℝ)
    (hs : ∀ w : V,
      HasSum (fun n : ℕ => f n w) (L w)) :
    HasSum
      (fun n : ℕ =>
        networkNeighborSum network v (f n))
      (networkNeighborSum network v L) := by
  classical
  unfold networkNeighborSum
  exact finite_sum_hasSum
    (Finset.univ.filter
      (fun w : V => network.adjacent v w))
    f L hs

/-- Adding a scalar multiple of the adjacency sum preserves the series identity. -/
private theorem coupledNeighborSum_hasSum
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (v : V)
    (f : ℕ → V → ℝ)
    (L : V → ℝ)
    (hs : ∀ w : V,
      HasSum (fun n : ℕ => f n w) (L w)) :
    HasSum
      (fun n : ℕ =>
        f n v + κ *
          networkNeighborSum network v (f n))
      (L v + κ *
        networkNeighborSum network v L) := by
  have hadj :=
    networkNeighborSum_hasSum network v f L hs
  exact (hs v).add (hadj.mul_left κ)

/-- The simultaneous generator commutes with summation of configuration
series whenever both coordinate sums are given at every vertex. This
identity applies to arbitrary coefficients and initial configurations. -/
theorem symmetric_network_generator_hasSum
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (F : ℕ → OscillatorConfiguration V)
    (L : OscillatorConfiguration V)
    (hs : ∀ w : V,
      HasSum (fun n : ℕ => (F n w).q) (L w).q ∧
      HasSum (fun n : ℕ => (F n w).p) (L w).p)
    (v : V) :
    HasSum
      (fun n : ℕ =>
        (symmetric_network_generator
          network κ (F n) v).q)
      (symmetric_network_generator network κ L v).q ∧
    HasSum
      (fun n : ℕ =>
        (symmetric_network_generator
          network κ (F n) v).p)
      (symmetric_network_generator network κ L v).p := by
  classical
  have hq :=
    coupledNeighborSum_hasSum network κ v
      (fun n w => (F n w).q)
      (fun w => (L w).q)
      (fun w => (hs w).1)
  have hp :=
    coupledNeighborSum_hasSum network κ v
      (fun n w => (F n w).p)
      (fun w => (L w).p)
      (fun w => (hs w).2)
  constructor
  · simpa only [symmetric_network_generator,
      networkNeighborSum, Finset.sum_filter] using hp
  · simpa only [symmetric_network_generator,
      networkNeighborSum, Finset.sum_filter] using hq.neg

end GeneratorSummation

end StandingWave
