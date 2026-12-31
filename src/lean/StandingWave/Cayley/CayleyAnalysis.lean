/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Cayley.CayleyExpansion
import StandingWave.Cayley.MidpointEvolution

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# The Cayley series and implicit midpoint evolution

Let G be the simultaneous network generator and let Y be the infinite
Cayley expansion of X. When the geometric ratio is less than one, the
midpoint of X and Y has a series with coefficients (h / 2)ⁿ. Applying G
term by term raises each generator power by one. Multiplying by h then
recovers the series for Y with its initial term X removed.

This proves the midpoint equation for Y. Uniqueness identifies every
solution with the series, so both the spatial bound and the global
truncation estimate apply to the exact endpoint.

The ratio condition is sufficient for this series argument. The midpoint
update itself is defined for every real step parameter.
-/

namespace StandingWave

section MidpointSeries

/-- Express each positive-order coefficient using the preceding geometric power. -/
private theorem cayleyCoefficient_succ
    (h : ℝ)
    (n : ℕ) :
    cayleyCoefficient h (n + 1) =
      h * (h / 2) ^ n := by
  simp [cayleyCoefficient, pow_succ]
  ring

/-- Averaging the identity and Cayley coefficients gives the geometric
coefficient at every order, including zero. -/
private theorem cayleyCoefficient_midpoint
    (h : ℝ)
    (n : ℕ) :
    ((if n = 0 then (1 : ℝ) else 0) +
      cayleyCoefficient h n) / 2 =
        (h / 2) ^ n := by
  by_cases hn : n = 0
  · subst n
    norm_num [cayleyCoefficient]
  · simp only [cayleyCoefficient,
      ite_eq_right hn]
    ring

/-- The Kronecker delta at zero selects the initial value of any real sequence. -/
private theorem kronecker_zero_hasSum
    (f : ℕ → ℝ) :
    HasSum
      (fun n : ℕ =>
        (if n = 0 then (1 : ℝ) else 0) * f n)
      (f 0) := by
  simpa +contextual using
    (hasSum_ite_eq (0 : ℕ) (f 0))

/-- If the Cayley-weighted series sums to L, the geometrically weighted
series sums to the midpoint of the initial term and L. -/
private theorem cayley_midpoint_hasSum
    (h : ℝ)
    (f : ℕ → ℝ)
    (L : ℝ)
    (hs : HasSum
      (fun n : ℕ => cayleyCoefficient h n * f n)
      L) :
    HasSum
      (fun n : ℕ => (h / 2) ^ n * f n)
      ((f 0 + L) / 2) := by
  have hzero := kronecker_zero_hasSum f
  have hadd := hzero.add hs
  have hterm :
      (fun n : ℕ => (h / 2) ^ n * f n) =
        (fun n : ℕ =>
          ((if n = 0 then (1 : ℝ) else 0) * f n +
            cayleyCoefficient h n * f n) / 2) := by
    funext n
    rw [← cayleyCoefficient_midpoint h n]
    ring
  rw [hterm]
  simpa only [div_eq_mul_inv] using
    hadd.mul_right (2 : ℝ)⁻¹

/-- Both coordinates of the midpoint are sums of geometrically weighted
generator iterates. -/
private theorem cayley_midpoint_coordinates_hasSum
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (X : OscillatorConfiguration V)
    (v : V)
    (hr : cayleyGeometricRatio network κ h < 1) :
    HasSum
      (fun n : ℕ =>
        (h / 2) ^ n *
          (generatorIter network κ n X v).q)
      (((X v).q +
        (infiniteCayleyExpansion network κ h X v).q) / 2) ∧
    HasSum
      (fun n : ℕ =>
        (h / 2) ^ n *
          (generatorIter network κ n X v).p)
      (((X v).p +
        (infiniteCayleyExpansion network κ h X v).p) / 2) := by
  obtain ⟨hq, hp⟩ :=
    cayleyGeneratorIter_coordinates_summable
      network κ h X v hr
  constructor
  · simpa only [generatorIter, infiniteCayleyExpansion] using
      (cayley_midpoint_hasSum h
        (fun n => (generatorIter network κ n X v).q)
        _ hq.hasSum)
  · simpa only [generatorIter, infiniteCayleyExpansion] using
      (cayley_midpoint_hasSum h
        (fun n => (generatorIter network κ n X v).p)
        _ hp.hasSum)

end MidpointSeries

section MidpointEquivalence

/-- Applying the generator to the midpoint shifts each generator power
up by one while leaving the geometric weights unchanged. -/
private theorem cayley_generated_midpoint_hasSum
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (X : OscillatorConfiguration V)
    (v : V)
    (hr : cayleyGeometricRatio network κ h < 1) :
    HasSum
      (fun n : ℕ =>
        (h / 2) ^ n *
          (generatorIter network κ (n + 1) X v).q)
      (symmetric_network_generator network κ
        (oscillator_configuration_midpoint X
          (infiniteCayleyExpansion network κ h X)) v).q ∧
    HasSum
      (fun n : ℕ =>
        (h / 2) ^ n *
          (generatorIter network κ (n + 1) X v).p)
      (symmetric_network_generator network κ
        (oscillator_configuration_midpoint X
          (infiniteCayleyExpansion network κ h X)) v).p := by
  let F : ℕ → OscillatorConfiguration V :=
    fun n =>
      oscillator_configuration_scale
        ((h / 2) ^ n)
        (generatorIter network κ n X)
  let M : OscillatorConfiguration V :=
    oscillator_configuration_midpoint X
      (infiniteCayleyExpansion network κ h X)
  have hs : ∀ w : V,
      HasSum (fun n : ℕ => (F n w).q) (M w).q ∧
      HasSum (fun n : ℕ => (F n w).p) (M w).p := by
    intro w
    exact cayley_midpoint_coordinates_hasSum
      network κ h X w hr
  have hgen :=
    symmetric_network_generator_hasSum
      network κ F M hs v
  simpa only [F, M, symmetric_network_generator_scale,
    generatorIter, oscillator_configuration_scale]
    using hgen

/-- Removing the initial term of the Cayley series gives h times the shifted
geometric sum. The argument also works at h = 0. -/
private theorem cayley_series_difference
    (h : ℝ)
    (f : ℕ → ℝ)
    (L M : ℝ)
    (hs : HasSum
      (fun n : ℕ =>
        cayleyCoefficient h n * f n) L)
    (hg : HasSum
      (fun n : ℕ =>
        (h / 2) ^ n * f (n + 1)) M) :
    L - f 0 = h * M := by
  have htail : HasSum
      (fun n : ℕ =>
        cayleyCoefficient h (n + 1) * f (n + 1))
      (h * M) := by
    simpa only [cayleyCoefficient_succ, mul_assoc]
      using hg.mul_left h
  have heq := hs.summable.tsum_eq_zero_add
  rw [hs.tsum_eq, htail.tsum_eq] at heq
  have hzero : cayleyCoefficient h 0 = 1 := by
    simp [cayleyCoefficient]
  rw [hzero, one_mul] at heq
  linarith

/-- When the geometric ratio is less than one, the infinite Cayley expansion
satisfies both coordinates of the implicit midpoint equation at every vertex. -/
theorem infiniteCayleyExpansion_satisfies_midpoint
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (X : OscillatorConfiguration V)
    (hr : cayleyGeometricRatio network κ h < 1) :
    ∀ v : V,
      (infiniteCayleyExpansion network κ h X v).q -
        (X v).q =
          h * (symmetric_network_generator network κ
            (oscillator_configuration_midpoint X
              (infiniteCayleyExpansion network κ h X))
            v).q ∧
      (infiniteCayleyExpansion network κ h X v).p -
        (X v).p =
          h * (symmetric_network_generator network κ
            (oscillator_configuration_midpoint X
              (infiniteCayleyExpansion network κ h X))
            v).p := by
  intro v
  obtain ⟨hq, hp⟩ :=
    cayleyGeneratorIter_coordinates_summable
      network κ h X v hr
  obtain ⟨hgq, hgp⟩ :=
    cayley_generated_midpoint_hasSum
      network κ h X v hr
  constructor
  · exact cayley_series_difference h
      (fun n => (generatorIter network κ n X v).q)
      _ _ hq.hasSum hgq
  · exact cayley_series_difference h
      (fun n => (generatorIter network κ n X v).p)
      _ _ hp.hasSum hgp

/-- By uniqueness, every midpoint solution equals the infinite Cayley
expansion whenever the geometric ratio is less than one. -/
theorem midpoint_solution_eq_infiniteCayleyExpansion
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (X Y : OscillatorConfiguration V)
    (hr : cayleyGeometricRatio network κ h < 1)
    (hstep : ∀ v : V,
      (Y v).q - (X v).q =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y) v).q ∧
      (Y v).p - (X v).p =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y) v).p) :
    Y = infiniteCayleyExpansion network κ h X := by
  exact symmetric_network_midpoint_unique
    network κ h X Y
    (infiniteCayleyExpansion network κ h X)
    hstep
    (infiniteCayleyExpansion_satisfies_midpoint
      network κ h X hr)

end MidpointEquivalence

section MidpointBounds

/-- For input supported at a single source, the target magnitude is bounded
by a geometric tail starting at d when no path of fewer than d edges reaches
the source from the target. The bound decreases with d even though actual
vertex magnitudes need not decrease with separation. -/
theorem symmetric_network_midpoint_exponential_bound
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (d : ℕ)
    (X Y : OscillatorConfiguration V)
    (source target : V)
    (hd : 0 < d)
    (hr : cayleyGeometricRatio network κ h < 1)
    (hsupport : ∀ w, w ≠ source →
      X w = { q := 0, p := 0 })
    (hfar : ∀ n : ℕ, n < d →
      ¬ ReachWithin network n target source)
    (hstep : ∀ v : V,
      (Y v).q - (X v).q =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y) v).q ∧
      (Y v).p - (X v).p =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y) v).p) :
    |(Y target).q| + |(Y target).p| ≤
      2 * configurationL1 X *
        ((cayleyGeometricRatio network κ h) ^ d /
          (1 - cayleyGeometricRatio network κ h)) := by
  rw [midpoint_solution_eq_infiniteCayleyExpansion
    network κ h X Y hr hstep]
  exact infiniteCayleyExpansion_exponential_bound
    network κ h d X source target
      hd hr hsupport hfar

/-- For arbitrary input, truncating the Cayley series after power N gives
a global L1 error bound for the exact midpoint solution. The first omitted
power is N + 1. This estimate requires no localization of the input. -/
theorem symmetric_network_midpoint_truncation_L1_le
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (N : ℕ)
    (X Y : OscillatorConfiguration V)
    (hr : cayleyGeometricRatio network κ h < 1)
    (hstep : ∀ v : V,
      (Y v).q - (X v).q =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y) v).q ∧
      (Y v).p - (X v).p =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y) v).p) :
    configurationL1 (V := V)
      (fun v =>
        { q :=
            (Y v).q -
            (finiteGeneratorExpansion
              network κ (cayleyCoefficient h) N X v).q
          p :=
            (Y v).p -
            (finiteGeneratorExpansion
              network κ (cayleyCoefficient h) N X v).p }) ≤
      2 * (cayleyGeometricRatio network κ h ^ (N + 1) /
        (1 - cayleyGeometricRatio network κ h)) *
        configurationL1 X := by
  rw [midpoint_solution_eq_infiniteCayleyExpansion
    network κ h X Y hr hstep]
  exact infiniteCayleyExpansion_truncation_L1_le
    network κ h N X hr

end MidpointBounds

end StandingWave
