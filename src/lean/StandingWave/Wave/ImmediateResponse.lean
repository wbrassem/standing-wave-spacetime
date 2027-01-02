/-
Copyright (c) 2027 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Wave.VertexEdgeEvolution

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Immediate response across an edge

A unit pulse released from rest gives each distinct neighbor unit initial
acceleration. A strict travel delay would require an interval of exact silence.
The result concerns the continuous-time graph wave equation and exact support.
It says nothing about detector thresholds or the velocity of a wave packet.
-/

namespace StandingWave

/-- A stationary zero with positive second derivative is followed by a positive interval. -/
private theorem positive_after_rest (f : ℝ → ℝ) (hf : Differentiable ℝ f)
    (h₀ : f 0 = 0) (hv : deriv f 0 = 0) (ha : 0 < deriv (deriv f) 0) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ t : ℝ, 0 < t → t < δ → 0 < f t := by
  have hd := (differentiableAt_of_deriv_ne_zero ha.ne').hasDerivAt
  obtain ⟨δ, hδ, hs⟩ := Metric.tendsto_nhdsWithin_nhds.mp hd.tendsto_slope_zero _ ha
  refine ⟨δ, hδ, ?_⟩
  intro t ht hlt
  obtain ⟨u, hu, hm⟩ := exists_hasDerivAt_eq_slope f (deriv f) ht
    hf.continuous.continuousOn (fun x _ => (hf x).hasDerivAt)
  have hu₀ : 0 < u := hu.1
  have huδ : dist u 0 < δ := by
    rw [Real.dist_eq, sub_zero, abs_of_pos hu₀]
    exact hu.2.trans hlt
  have hb := hs (x := u) (show u ≠ 0 from hu₀.ne') huδ
  simp only [zero_add, hv, sub_zero, smul_eq_mul, Real.dist_eq] at hb
  have hp : 0 < u⁻¹ * deriv f u := by linarith [(abs_lt.mp hb).1]
  have hvu : 0 < deriv f u := by
    by_contra! hn
    exact hp.not_ge (mul_nonpos_of_nonneg_of_nonpos (inv_pos.mpr hu₀).le hn)
  rw [hm, h₀, sub_zero, sub_zero] at hvu
  simpa only [zero_mul] using (lt_div_iff₀ ht).mp hvu

variable {V : Type*} [Fintype V] (net : OscillatorNetwork V)

/-- The negative Laplacian of a unit pulse is one at every distinct neighbor. -/
theorem neg_laplacian_at_neighbor (f : V → ℝ) {source target : V}
    (hsrc : f source = 1) (hoff : ∀ w, w ≠ source → f w = 0)
    (hne : target ≠ source) (hadj : net.adjacent target source) :
    -networkLaplacian net f target = 1 := by
  classical
  have hsum : networkNeighborSum net target f = 1 := by
    unfold networkNeighborSum
    rw [Finset.sum_eq_single source]
    · exact hsrc
    · exact fun w _ hw => hoff w hw
    · intro h
      exact (h (Finset.mem_filter.mpr ⟨Finset.mem_univ _, hadj⟩)).elim
  rw [networkLaplacian, hoff target hne, mul_zero, hsum, zero_sub, neg_neg]

/-- Only the target's wave equation at time zero and its initial rest are needed. -/
theorem graphWave_neighbor_positive (q : ℝ → V → ℝ) {source target : V}
    (hsrc : q 0 source = 1) (hoff : ∀ w, w ≠ source → q 0 w = 0)
    (hne : target ≠ source) (hadj : net.adjacent target source)
    (hd : Differentiable ℝ (fun t => q t target))
    (hv : deriv (fun t => q t target) 0 = 0)
    (hw : deriv (deriv (fun t => q t target)) 0 + networkLaplacian net (q 0) target = 0) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ t : ℝ, 0 < t → t < δ → 0 < q t target := by
  have ha := neg_laplacian_at_neighbor net (q 0) hsrc hoff hne hadj
  exact positive_after_rest _ hd (hoff target hne) hv (by linarith)

namespace VertexEdge

/-- The actual evolution from a unit pulse with zero edge data has no waiting time. -/
theorem neighbor_positive (f : V → ℝ) {source target : V}
    (hsrc : f source = 1) (hoff : ∀ w, w ≠ source → f w = 0)
    (hne : target ≠ source) (hadj : net.adjacent target source) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ t : ℝ, 0 < t → t < δ →
      0 < (evolution net (f, 0) t).1 target := by
  let q := fun t => (evolution net (f, 0) t).1
  let p := fun t => (evolution net (f, 0) t).2
  have he : ∀ t, EvolvesAt net q p t := evolution_evolvesAt net (f, 0)
  have hq : q 0 = f := by simp [q]
  have hp : p 0 = 0 := by simp [p]
  have hv : deriv (fun t => q t target) 0 = 0 := by
    rw [((he 0).1 target).deriv, hp]
    simp [adjoint, networkNeighborSum]
  exact graphWave_neighbor_positive net q (source := source) (target := target)
    (by rw [hq]; exact hsrc)
    (by rw [hq]; exact hoff) hne hadj (fun t => ((he t).1 target).differentiableAt)
    hv (wave_equation net q p he 0 target)

/-- Every proposed positive finite speed is violated across a positive-length edge.
The witness can be taken earlier than any prescribed positive deadline. -/
theorem response_before_cone (f : V → ℝ) {source target : V}
    (hsrc : f source = 1) (hoff : ∀ w, w ≠ source → f w = 0)
    (hne : target ≠ source) (hadj : net.adjacent target source)
    {length c deadline : ℝ} (hl : 0 < length) (hc : 0 < c) (hd : 0 < deadline) :
    ∃ t : ℝ, 0 < t ∧ t < deadline ∧ c * t < length ∧
      0 < (evolution net (f, 0) t).1 target := by
  obtain ⟨δ, hδ, hpos⟩ := neighbor_positive net f hsrc hoff hne hadj
  have hbound : 0 < min δ (min deadline (length / c)) :=
    lt_min_iff.mpr ⟨hδ, lt_min_iff.mpr ⟨hd, div_pos hl hc⟩⟩
  obtain ⟨t, ht, hb⟩ := exists_between hbound
  obtain ⟨htδ, hrest⟩ := lt_min_iff.mp hb
  obtain ⟨htd, htc⟩ := lt_min_iff.mp hrest
  exact ⟨t, ht, htd, by rw [mul_comm]; exact (lt_div_iff₀ hc).mp htc, hpos t ht htδ⟩

end VertexEdge
end StandingWave
