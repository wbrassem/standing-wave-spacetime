/-
Copyright (c) 2027 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Wave.GraphLaplacian

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# First-order wave dynamics on vertices and edges

Represent each undirected edge by two ordered entries. The edge pairing
therefore carries a factor of one half. Only the antisymmetric part on
adjacent pairs couples to vertices. Nonedge entries have zero time derivative
and may be initialized to zero. No orientation or regularity is required.

The vertex equation has the graph wave acceleration, but the sum of vertex
velocities must vanish. This gives a restriction on wave initial data.
-/

namespace StandingWave.VertexEdge

variable {V : Type*} (net : OscillatorNetwork V)

/-- Oriented difference, extended by zero off the graph. -/
noncomputable def gradient (q : V → ℝ) (v w : V) : ℝ := by
  classical
  exact if net.adjacent v w then q w - q v else 0

variable [Fintype V]

/-- Adjoint for the half-weighted edge pairing. -/
noncomputable def adjoint (p : V → V → ℝ) (v : V) : ℝ :=
  networkNeighborSum net v (fun w => (p w v - p v w) / 2)

/-- Each neighbor contributes exactly one difference, even with both orientations. -/
theorem adjoint_gradient (q : V → ℝ) (v : V) :
    adjoint net (gradient net q) v = networkLaplacian net q v := by
  classical
  rw [networkLaplacian_eq_sum]
  unfold adjoint networkNeighborSum
  apply Finset.sum_congr rfl
  intro w hw
  have h := (Finset.mem_filter.mp hw).2
  simp only [gradient, ite_eq_left h, ite_eq_left (net.symmetric v w h)]
  ring

/-- Discrete integration by parts with both edge orientations represented. -/
theorem pairing (q : V → ℝ) (p : V → V → ℝ) :
    (∑ v, q v * adjoint net p v) =
      (∑ v, ∑ w, gradient net q v w * p v w) / 2 := by
  classical
  have flip : (∑ v, ∑ w, if net.adjacent v w then q v * p w v else 0) =
      ∑ v, ∑ w, if net.adjacent v w then q w * p v w else 0 := by
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro v _
    apply Finset.sum_congr rfl
    intro w _
    have hs : net.adjacent w v ↔ net.adjacent v w :=
      ⟨net.symmetric w v, net.symmetric v w⟩
    simp only [hs]
  have splitTerm (v w : V) :
      q v * (if net.adjacent v w then (p w v - p v w) / 2 else 0) =
        ((if net.adjacent v w then q v * p w v else 0) -
          (if net.adjacent v w then q v * p v w else 0)) / 2 := by
    split <;> ring
  unfold adjoint networkNeighborSum
  -- Distribute q before collecting the common denominator.
  simp only [Finset.sum_filter]
  simp only [Finset.mul_sum, splitTerm]
  simp only [← Finset.sum_div, Finset.sum_sub_distrib]
  rw [flip, ← Finset.sum_sub_distrib]
  congr 1
  apply Finset.sum_congr rfl
  intro v _
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro w _
  by_cases h : net.adjacent v w
  · simp only [gradient, ite_eq_left h, sub_mul]
  · simp [gradient, h]

/-- Vertex and edge components of the simultaneous generator. -/
noncomputable def generator (q : V → ℝ) (p : V → V → ℝ) :
    (V → ℝ) × (V → V → ℝ) :=
  (fun v => -adjoint net p v, gradient net q)

/-- Skew-adjointness in the vertex plus half-weighted edge pairing. -/
theorem generator_skew (q r : V → ℝ) (p s : V → V → ℝ) :
    (∑ v, q v * (generator net r s).1 v) +
      (∑ v, ∑ w, p v w * (generator net r s).2 v w) / 2 =
    -((∑ v, r v * (generator net q p).1 v) +
      (∑ v, ∑ w, s v w * (generator net q p).2 v w) / 2) := by
  have hp (v w : V) : p v w * gradient net r v w =
      gradient net r v w * p v w := mul_comm _ _
  have hs (v w : V) : s v w * gradient net q v w =
      gradient net q v w * s v w := mul_comm _ _
  simp only [generator, mul_neg, Finset.sum_neg_distrib, hp, hs, pairing]
  ring

/-- The vertex block of the square is exactly minus the graph Laplacian. -/
theorem generator_sq_vertex (q : V → ℝ) (p : V → V → ℝ) (v : V) :
    (generator net (generator net q p).1 (generator net q p).2).1 v =
      -networkLaplacian net q v := by
  change -adjoint net (gradient net q) v = _
  rw [adjoint_gradient]

/-- Uniform vertex drift is excluded, even on a regular ring. -/
theorem vertex_rate_sum_zero (q : V → ℝ) (p : V → V → ℝ) :
    (∑ v, (generator net q p).1 v) = 0 := by
  have h : (∑ v, adjoint net p v) = 0 := by
    simpa [gradient] using pairing net (fun _ => 1) p
  change (∑ v, -adjoint net p v) = 0
  rw [Finset.sum_neg_distrib, h, neg_zero]

/-- First-order evolution of both fields at a given time. -/
def EvolvesAt (q : ℝ → V → ℝ) (p : ℝ → V → V → ℝ) (t : ℝ) : Prop :=
  (∀ v, HasDerivAt (fun s => q s v) (-adjoint net (p t) v) t) ∧
  (∀ v w, HasDerivAt (fun s => p s v w) (gradient net (q t) v w) t)

/-- Eliminate the edge field from any differentiable solution. -/
theorem wave_equation (q : ℝ → V → ℝ) (p : ℝ → V → V → ℝ)
    (he : ∀ s, EvolvesAt net q p s) (t : ℝ) (v : V) :
    deriv (deriv (fun s => q s v)) t + networkLaplacian net (q t) v = 0 := by
  have hv : deriv (fun s => q s v) = fun s => -adjoint net (p s) v :=
    funext fun s => ((he s).1 v).deriv
  have hd : HasDerivAt (fun s => adjoint net (p s) v)
      (adjoint net (gradient net (q t)) v) t := by
    unfold adjoint
    apply networkNeighborSum_hasDerivAt net (fun s w => (p s w v - p s v w) / 2)
    intro w
    exact (((he t).2 w v).sub ((he t).2 v w)).div_const 2
  have hneg : HasDerivAt (fun s => -adjoint net (p s) v)
      (-adjoint net (gradient net (q t)) v) t := hd.neg
  rw [hv, hneg.deriv, adjoint_gradient, neg_add_cancel]

/-- The signed vertex sum has zero derivative. Individual rates may be nonzero. -/
theorem vertexSum_derivative (q : ℝ → V → ℝ) (p : ℝ → V → V → ℝ)
    (t : ℝ) (he : EvolvesAt net q p t) :
    HasDerivAt (fun r => ∑ v, q r v) 0 t := by
  have hz : (∑ v, -adjoint net (p t) v) = 0 :=
    vertex_rate_sum_zero net (q t) (p t)
  rw [← hz]
  exact HasDerivAt.fun_sum (u := Finset.univ) (A := fun v r => q r v)
    (A' := fun v => -adjoint net (p t) v) (fun v _ => he.1 v)

/-- The total vertex field is constant along every solution, even on irregular graphs. -/
theorem vertexSum_conserved (q : ℝ → V → ℝ) (p : ℝ → V → V → ℝ)
    (he : ∀ r, EvolvesAt net q p r) (s t : ℝ) :
    (∑ v, q t v) = ∑ v, q s v := by
  have h := fun r => vertexSum_derivative net q p r (he r)
  exact is_const_of_deriv_eq_zero (f := fun r => ∑ v, q r v)
    (fun r => (h r).differentiableAt) (fun r => (h r).deriv) t s

/-- Sum of vertex squares plus one half of the ordered edge squares. -/
noncomputable def magnitudeSq (q : V → ℝ) (p : V → V → ℝ) : ℝ :=
  (∑ v, (q v) ^ 2) + (∑ v, ∑ w, (p v w) ^ 2) / 2

private theorem sumSquares_derivative (f : ℝ → V → ℝ) (g : V → ℝ) (t : ℝ)
    (hf : ∀ v, HasDerivAt (fun s => f s v) (g v) t) :
    HasDerivAt (fun s => ∑ v, (f s v) ^ 2) (2 * ∑ v, f t v * g v) t := by
  rw [Finset.mul_sum]
  refine HasDerivAt.fun_sum (u := Finset.univ) (A := fun v s => (f s v) ^ 2)
    (A' := fun v => 2 * (f t v * g v)) ?_
  intro v _
  simpa [mul_assoc] using! (hf v).pow 2

/-- The edge gain cancels the vertex loss at every instant. -/
theorem magnitudeSq_derivative (q : ℝ → V → ℝ) (p : ℝ → V → V → ℝ)
    (t : ℝ) (he : EvolvesAt net q p t) :
    HasDerivAt (fun s => magnitudeSq (q s) (p s)) 0 t := by
  have hq := sumSquares_derivative q (fun v => -adjoint net (p t) v) t he.1
  have hp : HasDerivAt (fun s => ∑ v, ∑ w, (p s v w) ^ 2)
      (∑ v, 2 * ∑ w, p t v w * gradient net (q t) v w) t := by
    refine HasDerivAt.fun_sum (u := Finset.univ)
      (A := fun v s => ∑ w, (p s v w) ^ 2)
      (A' := fun v => 2 * ∑ w, p t v w * gradient net (q t) v w) ?_
    intro v _
    exact sumSquares_derivative (fun s => p s v) (gradient net (q t) v) t (he.2 v)
  have hr := hq.add (hp.div_const 2)
  have hc (v w : V) : p t v w * gradient net (q t) v w =
      gradient net (q t) v w * p t v w := mul_comm _ _
  simp only [mul_neg, Finset.sum_neg_distrib, hc] at hr
  rw [pairing, ← Finset.mul_sum] at hr
  have cancel (a : ℝ) : -(2 * (a / 2)) + 2 * a / 2 = 0 := by ring
  rw [cancel] at hr
  exact hr

/-- All-time conservation for any trajectory satisfying both first-order laws. -/
theorem magnitudeSq_conserved (q : ℝ → V → ℝ) (p : ℝ → V → V → ℝ)
    (he : ∀ r, EvolvesAt net q p r) (s t : ℝ) :
    magnitudeSq (q t) (p t) = magnitudeSq (q s) (p s) := by
  have h := fun r => magnitudeSq_derivative net q p r (he r)
  exact is_const_of_deriv_eq_zero (f := fun r => magnitudeSq (q r) (p r))
    (fun r => (h r).differentiableAt) (fun r => (h r).deriv) t s

end StandingWave.VertexEdge
