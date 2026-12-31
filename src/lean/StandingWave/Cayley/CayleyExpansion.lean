/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Generator.GeneratorAnalysis

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Cayley expansions of the network generator

For the generator G, the formal series is X plus the sum of terms
2 (h / 2)ⁿ Gⁿ X over positive n. A truncation of order N includes power N.

Writing Δ for the maximum neighbor count, set r = |h| (1 + |κ| Δ) / 2.
When r < 1, the coordinate series converge absolutely. The same geometric
estimate controls two different tails.

* For input supported at one vertex, separation by at least d edges
  eliminates all powers below d at the target.
* For arbitrary input, truncation at order N omits powers starting at N + 1.
  The resulting error estimate holds for the entire configuration.

The identification of the series with the implicit midpoint update belongs
to `StandingWave.Cayley.CayleyAnalysis`.
-/

namespace StandingWave

section CayleyCoefficients

/-- The identity term has coefficient one. Every positive power n has
coefficient 2 (h / 2)ⁿ. -/
noncomputable def cayleyCoefficient
    (h : ℝ)
    (n : ℕ) : ℝ :=
  if n = 0 then 1
  else 2 * (h / 2) ^ n

/-- At positive orders the weighted power of K has an exact geometric form. -/
private theorem cayleyCoefficient_abs_mul_pow
    (h K : ℝ)
    (n : ℕ)
    (hn : 0 < n) :
    |cayleyCoefficient h n| * K ^ n =
      2 * (|h| / 2 * K) ^ n := by
  unfold cayleyCoefficient
  rw [ite_eq_right (Nat.ne_of_gt hn)]
  rw [abs_mul, abs_pow, abs_div]
  rw [abs_of_pos (by norm_num : (0 : ℝ) < 2)]
  rw [mul_pow, mul_assoc]

/-- The ratio in the geometric bound for Cayley terms. The condition r < 1
is imposed separately where convergence or a uniform tail bound is needed. -/
noncomputable def cayleyGeometricRatio
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ) : ℝ :=
  |h| / 2 *
    (1 + |κ| *
      (networkMaxNeighborCount network : ℝ))

/-- The ratio is nonnegative for every real coupling and step parameter. -/
theorem cayleyGeometricRatio_nonneg
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ) :
    0 ≤ cayleyGeometricRatio network κ h := by
  unfold cayleyGeometricRatio
  positivity

/-- Bound the weighted generator growth factor at all orders, including zero. -/
private theorem cayleyCoefficient_abs_mul_pow_le
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (n : ℕ) :
    |cayleyCoefficient h n| *
      (1 + |κ| *
        (networkMaxNeighborCount network : ℝ)) ^ n ≤
      2 * (cayleyGeometricRatio network κ h) ^ n := by
  by_cases hn : n = 0
  · subst n
    norm_num [cayleyCoefficient]
  · have hnpos : 0 < n :=
      Nat.pos_of_ne_zero hn
    unfold cayleyGeometricRatio
    rw [cayleyCoefficient_abs_mul_pow h _ n hnpos]

/-- The global L1 magnitude of a single term is at most 2 rⁿ times the initial
L1 magnitude. This estimate holds for every step parameter. -/
theorem cayleyGeneratorIter_L1_le
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (n : ℕ)
    (X : OscillatorConfiguration V) :
    configurationL1
      (oscillator_configuration_scale
        (cayleyCoefficient h n)
        (generatorIter network κ n X)) ≤
      2 * (cayleyGeometricRatio network κ h) ^ n *
        configurationL1 X := by
  apply le_trans
    (scaledGeneratorIter_L1_le
      network κ (cayleyCoefficient h n) n X)
  rw [← mul_assoc]
  exact mul_le_mul_of_nonneg_right
    (cayleyCoefficient_abs_mul_pow_le network κ h n)
    (configurationL1_nonneg X)

end CayleyCoefficients

section FiniteCayleyBounds

/-- For a single possible source at least d edges away, only powers from d
through N enter the bound. Positive d excludes the identity term. -/
theorem finiteCayleyExpansion_vertex_L1_tail_le
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (N d : ℕ)
    (X : OscillatorConfiguration V)
    (source target : V)
    (hd : 0 < d)
    (hsupport : ∀ w, w ≠ source →
      X w = { q := 0, p := 0 })
    (hfar : ∀ n : ℕ, n < d →
      ¬ ReachWithin network n target source) :
    |(finiteGeneratorExpansion network κ
        (cayleyCoefficient h) N X target).q| +
      |(finiteGeneratorExpansion network κ
        (cayleyCoefficient h) N X target).p| ≤
      2 * configurationL1 X *
        ∑ n ∈ (Finset.range (N + 1)).filter
          (fun n => d ≤ n),
          (cayleyGeometricRatio network κ h) ^ n := by
  apply le_trans
    (finiteGeneratorExpansion_vertex_L1_tail_le
      network κ (cayleyCoefficient h)
        N d X source target hsupport hfar)
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro n hn
  have hdn : d ≤ n :=
    (Finset.mem_filter.mp hn).2
  have hnpos : 0 < n :=
    lt_of_lt_of_le hd hdn
  rw [← mul_assoc,
      cayleyCoefficient_abs_mul_pow h _ n hnpos]
  unfold cayleyGeometricRatio
  exact le_of_eq (by ring)

/-- A telescoping identity for a geometric tail with exclusive upper limit N.
The maximum handles an empty tail, and the identity also holds at r = 1. -/
private theorem finiteGeometricTail_identity
    (r : ℝ)
    (N d : ℕ) :
    (1 - r) *
      (∑ n ∈ (Finset.range N).filter
        (fun n => d ≤ n), r ^ n) =
      r ^ d - r ^ (max d N) := by
  simp only [Finset.sum_filter]
  induction N with
  | zero =>
      simp
  | succ N ih =>
      rw [Finset.sum_range_succ, mul_add, ih]
      by_cases hd : d ≤ N
      · rw [ite_eq_left hd,
            max_eq_right hd,
            max_eq_right (Nat.le_succ_of_le hd),
            pow_succ]
        ring
      · have hNd : N < d :=
          Nat.lt_of_not_ge hd
        rw [ite_eq_right hd,
            max_eq_left (Nat.le_of_lt hNd),
            max_eq_left hNd]
        ring

/-- For 0 ≤ r < 1 the finite geometric tail is bounded independently of N. -/
private theorem finiteGeometricTail_le
    (r : ℝ)
    (N d : ℕ)
    (hr0 : 0 ≤ r)
    (hr1 : r < 1) :
    (∑ n ∈ (Finset.range N).filter
      (fun n => d ≤ n), r ^ n) ≤
        r ^ d / (1 - r) := by
  have hpos : 0 < 1 - r := sub_pos.mpr hr1
  have hpow : 0 ≤ r ^ (max d N) :=
    pow_nonneg hr0 _
  apply (le_div_iff₀ hpos).mpr
  rw [mul_comm, finiteGeometricTail_identity]
  exact sub_le_self _ hpow

/-- For r < 1 the upper bound at a target decays geometrically with the
separation threshold d, uniformly in the truncation order N. -/
theorem finiteCayleyExpansion_exponential_bound
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (N d : ℕ)
    (X : OscillatorConfiguration V)
    (source target : V)
    (hd : 0 < d)
    (hr : cayleyGeometricRatio network κ h < 1)
    (hsupport : ∀ w, w ≠ source →
      X w = { q := 0, p := 0 })
    (hfar : ∀ n : ℕ, n < d →
      ¬ ReachWithin network n target source) :
    |(finiteGeneratorExpansion network κ
        (cayleyCoefficient h) N X target).q| +
      |(finiteGeneratorExpansion network κ
        (cayleyCoefficient h) N X target).p| ≤
      2 * configurationL1 X *
        ((cayleyGeometricRatio network κ h) ^ d /
          (1 - cayleyGeometricRatio network κ h)) := by
  have hr0 :=
    cayleyGeometricRatio_nonneg network κ h
  have hL1 : 0 ≤ configurationL1 X :=
    configurationL1_nonneg X
  apply le_trans
    (finiteCayleyExpansion_vertex_L1_tail_le
      network κ h N d X source target
        hd hsupport hfar)
  exact mul_le_mul_of_nonneg_left
    (finiteGeometricTail_le
      (cayleyGeometricRatio network κ h)
      (N + 1) d hr0 hr)
    (mul_nonneg (by norm_num) hL1)

end FiniteCayleyBounds

section CayleyConvergence

/-- When r < 1 the geometric majorant is summable for arbitrary initial data. -/
private theorem cayleyMajorant_summable
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (X : OscillatorConfiguration V)
    (hr : cayleyGeometricRatio network κ h < 1) :
    Summable (fun n : ℕ =>
      2 * (cayleyGeometricRatio network κ h) ^ n *
        configurationL1 X) := by
  have hr0 :=
    cayleyGeometricRatio_nonneg network κ h
  have hgeom :=
    summable_geometric_of_lt_one hr0 hr
  exact (hgeom.mul_left 2).mul_right
    (configurationL1 X)

/-- At each vertex the sum of the absolute coordinate contributions is
summable by comparison with the geometric majorant. -/
theorem cayleyGeneratorIter_vertex_L1_summable
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (X : OscillatorConfiguration V)
    (v : V)
    (hr : cayleyGeometricRatio network κ h < 1) :
    Summable (fun n : ℕ =>
      |cayleyCoefficient h n *
        (generatorIter network κ n X v).q| +
      |cayleyCoefficient h n *
        (generatorIter network κ n X v).p|) := by
  have hmajor :=
    cayleyMajorant_summable network κ h X hr
  apply Summable.of_nonneg_of_le _ _ hmajor
  · intro n
    exact add_nonneg (abs_nonneg _) (abs_nonneg _)
  · intro n
    apply le_trans
      (weightedGeneratorIter_vertex_L1_le
        network κ (cayleyCoefficient h) n X v)
    rw [← mul_assoc]
    exact mul_le_mul_of_nonneg_right
      (cayleyCoefficient_abs_mul_pow_le network κ h n)
      (configurationL1_nonneg X)

/-- Both real coordinate series are summable at each vertex when r < 1. -/
theorem cayleyGeneratorIter_coordinates_summable
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (X : OscillatorConfiguration V)
    (v : V)
    (hr : cayleyGeometricRatio network κ h < 1) :
    Summable (fun n : ℕ =>
      cayleyCoefficient h n *
        (generatorIter network κ n X v).q) ∧
    Summable (fun n : ℕ =>
      cayleyCoefficient h n *
        (generatorIter network κ n X v).p) := by
  have hsum :=
    cayleyGeneratorIter_vertex_L1_summable
      network κ h X v hr
  constructor
  · apply Summable.of_norm_bounded hsum
    intro n
    rw [Real.norm_eq_abs]
    exact le_add_of_nonneg_right (abs_nonneg _)
  · apply Summable.of_norm_bounded hsum
    intro n
    rw [Real.norm_eq_abs]
    exact le_add_of_nonneg_left (abs_nonneg _)

/-- Form the two coordinate sums at each vertex using `tsum`. The definition
accepts every h. The convergence theorem below supplies the limit interpretation
when the geometric ratio is less than one. -/
noncomputable def infiniteCayleyExpansion
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (X : OscillatorConfiguration V) :
    OscillatorConfiguration V :=
  fun v =>
    ⟨∑' n : ℕ,
       cayleyCoefficient h n *
         (generatorIter network κ n X v).q,
     ∑' n : ℕ,
       cayleyCoefficient h n *
         (generatorIter network κ n X v).p⟩

open Filter Topology in
/-- The order N expansions converge coordinatewise to the infinite expansion
when r < 1. The partial sums contain N + 1 terms. -/
theorem finiteCayleyExpansion_tendsto
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (X : OscillatorConfiguration V)
    (v : V)
    (hr : cayleyGeometricRatio network κ h < 1) :
    Tendsto
      (fun N : ℕ =>
        (finiteGeneratorExpansion network κ
          (cayleyCoefficient h) N X v).q)
      atTop
      (𝓝 (infiniteCayleyExpansion network κ h X v).q) ∧
    Tendsto
      (fun N : ℕ =>
        (finiteGeneratorExpansion network κ
          (cayleyCoefficient h) N X v).p)
      atTop
      (𝓝 (infiniteCayleyExpansion network κ h X v).p) := by
  obtain ⟨hq, hp⟩ :=
    cayleyGeneratorIter_coordinates_summable
      network κ h X v hr
  have hshift :
      Tendsto (fun N : ℕ => N + 1) atTop atTop := by
    apply tendsto_atTop.2
    intro b
    exact eventually_atTop.2
      ⟨b, fun n hn => by omega⟩
  constructor
  · exact hq.hasSum.tendsto_sum_nat.comp hshift
  · exact hp.hasSum.tendsto_sum_nat.comp hshift

open Filter Topology in
/-- The uniform spatial bound passes to the limit at a target separated
from the single possible source by at least d edges. -/
theorem infiniteCayleyExpansion_exponential_bound
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (d : ℕ)
    (X : OscillatorConfiguration V)
    (source target : V)
    (hd : 0 < d)
    (hr : cayleyGeometricRatio network κ h < 1)
    (hsupport : ∀ w, w ≠ source →
      X w = { q := 0, p := 0 })
    (hfar : ∀ n : ℕ, n < d →
      ¬ ReachWithin network n target source) :
    |(infiniteCayleyExpansion network κ h X target).q| +
      |(infiniteCayleyExpansion network κ h X target).p| ≤
      2 * configurationL1 X *
        ((cayleyGeometricRatio network κ h) ^ d /
          (1 - cayleyGeometricRatio network κ h)) := by
  obtain ⟨hq, hp⟩ :=
    finiteCayleyExpansion_tendsto
      network κ h X target hr
  have hlim := hq.abs.add hp.abs
  apply le_of_tendsto hlim
  exact Filter.Eventually.of_forall
    (fun N =>
      finiteCayleyExpansion_exponential_bound
        network κ h N d X source target
          hd hr hsupport hfar)

end CayleyConvergence

section CayleyTruncationBounds

/-- For N ≤ M, the global L1 difference of the two truncations is bounded
by a geometric tail starting at N + 1, independently of M. -/
theorem finiteCayleyExpansion_sub_L1_le
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (M N : ℕ)
    (X : OscillatorConfiguration V)
    (hNM : N ≤ M)
    (hr : cayleyGeometricRatio network κ h < 1) :
    configurationL1 (V := V)
      (fun v =>
        { q :=
            (finiteGeneratorExpansion
              network κ (cayleyCoefficient h) M X v).q -
            (finiteGeneratorExpansion
              network κ (cayleyCoefficient h) N X v).q
          p :=
            (finiteGeneratorExpansion
              network κ (cayleyCoefficient h) M X v).p -
            (finiteGeneratorExpansion
              network κ (cayleyCoefficient h) N X v).p }) ≤
      2 * (cayleyGeometricRatio network κ h ^ (N + 1) /
        (1 - cayleyGeometricRatio network κ h)) *
        configurationL1 X := by
  apply le_trans
    (finiteGeneratorExpansion_sub_L1_le
      network κ (cayleyCoefficient h) M N X hNM)
  apply le_trans
    (Finset.sum_le_sum (fun n _ =>
      cayleyGeneratorIter_L1_le network κ h n X))
  rw [← Finset.sum_mul, ← Finset.mul_sum]
  exact mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_left
      (finiteGeometricTail_le
        (cayleyGeometricRatio network κ h)
        (M + 1) (N + 1)
        (cayleyGeometricRatio_nonneg network κ h)
        hr)
      (by norm_num))
    (configurationL1_nonneg X)

open Filter Topology in
/-- For r < 1, the global L1 error at order N is at most
2 r^(N + 1) / (1 - r) times the initial L1 magnitude. No support restriction
is needed. -/
theorem infiniteCayleyExpansion_truncation_L1_le
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (N : ℕ)
    (X : OscillatorConfiguration V)
    (hr : cayleyGeometricRatio network κ h < 1) :
    configurationL1 (V := V)
      (fun v =>
        { q :=
            (infiniteCayleyExpansion
              network κ h X v).q -
            (finiteGeneratorExpansion
              network κ (cayleyCoefficient h) N X v).q
          p :=
            (infiniteCayleyExpansion
              network κ h X v).p -
            (finiteGeneratorExpansion
              network κ (cayleyCoefficient h) N X v).p }) ≤
      2 * (cayleyGeometricRatio network κ h ^ (N + 1) /
        (1 - cayleyGeometricRatio network κ h)) *
        configurationL1 X := by
  let Y := fun M =>
    finiteGeneratorExpansion
      network κ (cayleyCoefficient h) M X
  let Z := infiniteCayleyExpansion network κ h X
  have hlim :
      Tendsto
        (fun M =>
          ∑ v : V,
            (|(Y M v).q - (Y N v).q| +
             |(Y M v).p - (Y N v).p|))
        atTop
        (𝓝 (∑ v : V,
          (|(Z v).q - (Y N v).q| +
           |(Z v).p - (Y N v).p|))) := by
    apply tendsto_finsetSum
    intro v _
    obtain ⟨hq, hp⟩ :=
      finiteCayleyExpansion_tendsto network κ h X v hr
    exact (hq.sub tendsto_const_nhds).abs.add
      (hp.sub tendsto_const_nhds).abs
  apply le_of_tendsto hlim
  filter_upwards [eventually_ge_atTop N] with M hNM
  exact finiteCayleyExpansion_sub_L1_le
    network κ h M N X hNM hr

end CayleyTruncationBounds

end StandingWave
