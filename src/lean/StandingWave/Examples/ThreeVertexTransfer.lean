/-
Copyright (c) 2027 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Examples.ThreeVertexExample
import StandingWave.Wave.VertexEdgeEvolution

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Failure of perfect transfer on the three-vertex path

A unit pulse at 0 excites a constant mode and two oscillating modes.
The target displacement could reach one only if both cosines attained
the required extremes simultaneously. Their frequency ratio is irrational.
This pointwise strict inequality gives no uniform gap below one.
-/

namespace StandingWave.ThreeVertexTransfer

open StandingWave.VertexEdge

noncomputable section

/-- A unit pulse at one vertex with zero initial edge field. -/
def localized (i : Fin 3) : VertexEdge.State (Fin 3) :=
  (fun v => if v = i then 1 else 0, 0)

private def slow (v : Fin 3) : ℝ := if v = 0 then 1 else if v = 1 then 0 else -1
private def fast (v : Fin 3) : ℝ := if v = 1 then -2 else 1

private def fastIntegral (t : ℝ) : ℝ :=
  Real.sin (Real.sqrt 3 * t) * Real.sqrt 3 / 18

private theorem fastIntegral_deriv (t : ℝ) :
    HasDerivAt fastIntegral (Real.cos (Real.sqrt 3 * t) / 6) t := by
  have h := ((((hasDerivAt_id' t).const_mul (Real.sqrt 3)).sin).mul_const
    (Real.sqrt 3)).div_const 18
  unfold fastIntegral
  convert h using 1
  have hs := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 3)
  linear_combination -(Real.cos (Real.sqrt 3 * t) / 18) * hs

private def q (t : ℝ) (v : Fin 3) : ℝ :=
  1 / 3 + slow v * (Real.cos t / 2) + fast v * (Real.cos (Real.sqrt 3 * t) / 6)

private def p (t : ℝ) (v w : Fin 3) : ℝ :=
  VertexEdge.gradient exampleChain slow v w * (Real.sin t / 2) +
    VertexEdge.gradient exampleChain fast v w * fastIntegral t

private theorem solves (t : ℝ) : EvolvesAt exampleChain q p t := by
  constructor
  · intro v
    have h₁ := (((Real.hasDerivAt_cos t).div_const 2).const_mul (slow v)).const_add
      (1 / 3 : ℝ)
    have h₂ := ((((hasDerivAt_id' t).const_mul (Real.sqrt 3)).cos).div_const 6).const_mul
      (fast v)
    unfold q
    convert h₁.add h₂ using 1
    simp only [VertexEdge.adjoint, networkNeighborSum, Finset.sum_filter, Fin.sum_univ_succ]
    fin_cases v <;>
      norm_num [exampleChain, p, VertexEdge.gradient, slow, fast, fastIntegral] <;> ring
  · intro v w
    have h₁ := ((Real.hasDerivAt_sin t).div_const 2).const_mul
      (VertexEdge.gradient exampleChain slow v w)
    have h₂ := (fastIntegral_deriv t).const_mul (VertexEdge.gradient exampleChain fast v w)
    unfold p
    convert h₁.add h₂ using 1
    by_cases h : exampleChain.adjacent v w
    · simp only [VertexEdge.gradient, ite_eq_left h, q]
      ring
    · simp [VertexEdge.gradient, h]

private theorem initial_state : (q 0, p 0) = localized 0 := by
  apply Prod.ext
  · funext v
    fin_cases v <;> norm_num [q, slow, fast, localized]
  · funext v w
    simp [p, fastIntegral, localized]

/-- Use the same common rate rescaling as in the two-vertex experiment. -/
def trajectory (κ t : ℝ) : VertexEdge.State (Fin 3) :=
  VertexEdge.evolution exampleChain (localized 0) (κ * t)

/-- Displacement at the far end of the chain, identified by P09g uniqueness. -/
theorem endpoint (κ t : ℝ) :
    (trajectory κ t).1 2 =
      1 / 3 - Real.cos (κ * t) / 2 + Real.cos (Real.sqrt 3 * (κ * t)) / 6 := by
  have h := evolution_unique exampleChain (VertexEdge.evolution exampleChain (localized 0))
    (fun s => (q s, p s)) (evolution_evolvesAt exampleChain (localized 0)) solves 0
    ((evolution_zero exampleChain (localized 0)).trans initial_state.symm)
  rw [trajectory, h]
  norm_num [q, slow, fast, sub_eq_add_neg]

/-- The slow mode cannot reverse exactly while the fast mode returns exactly. -/
theorem incompatible_phases (s : ℝ) (hslow : Real.cos s = -1)
    (hfast : Real.cos (Real.sqrt 3 * s) = 1) : False := by
  obtain ⟨n, hn⟩ := Real.sin_eq_zero_iff.mp (Real.sin_eq_zero_iff_cos_eq.mpr (Or.inr hslow))
  obtain ⟨m, hm⟩ := Real.sin_eq_zero_iff.mp (Real.sin_eq_zero_iff_cos_eq.mpr (Or.inl hfast))
  have hn0 : (n : ℝ) ≠ 0 := by
    intro hz
    rw [hz, zero_mul] at hn
    rw [← hn, Real.cos_zero] at hslow
    norm_num at hslow
  have hirr : Irrational (Real.sqrt 3) := by
    simpa using (show Nat.Prime 3 by decide).irrational_sqrt
  apply hirr.ne_rational m n
  apply (eq_div_iff hn0).mpr
  apply mul_right_cancel₀ Real.pi_pos.ne'
  rw [mul_assoc, hn, hm]

/-- The far displacement is strictly below one at every time and every common rate. -/
theorem endpoint_lt_one (κ t : ℝ) : (trajectory κ t).1 2 < 1 := by
  rw [endpoint]
  have bounds (x : ℝ) : -1 ≤ Real.cos x ∧ Real.cos x ≤ 1 := by
    constructor
    · nlinarith [Real.sin_sq_add_cos_sq x, sq_nonneg (Real.sin x), sq_nonneg (Real.cos x + 1)]
    · nlinarith [Real.sin_sq_add_cos_sq x, sq_nonneg (Real.sin x), sq_nonneg (Real.cos x - 1)]
  have hs := (bounds (κ * t)).1
  have hf := (bounds (Real.sqrt 3 * (κ * t))).2
  by_contra! h
  exact incompatible_phases (κ * t) (by linarith) (by linarith)

/-- In particular, the full state never equals the reflected unit pulse. -/
theorem no_complete_transfer (κ t : ℝ) : trajectory κ t ≠ localized 2 := by
  intro he
  have h := endpoint_lt_one κ t
  rw [he] at h
  simp [localized] at h

end

end StandingWave.ThreeVertexTransfer
