/-
Copyright (c) 2027 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Wave.VertexEdge

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Global vertex-edge evolution

Exponentiation constructs a solution for every initial pair of fields.
The conserved magnitude of the difference gives uniqueness, including
the components of the edge field invisible to the vertex equation.
-/

namespace StandingWave.VertexEdge

/-- A vertex field together with its ordered edge field. -/
abbrev State (V : Type*) := (V → ℝ) × (V → V → ℝ)

variable {V : Type*} [Fintype V] (net : OscillatorNetwork V)

/-- The simultaneous generator as a continuous linear operator. -/
noncomputable def evolutionOperator : State V →L[ℝ] State V := by
  classical
  let A : State V →ₗ[ℝ] State V :=
    { toFun := fun x => generator net x.1 x.2
      map_add' := by
        intro x y
        apply Prod.ext
        · funext v
          change -adjoint net (x.2 + y.2) v = -adjoint net x.2 v + -adjoint net y.2 v
          rw [← neg_add]
          apply congrArg Neg.neg
          unfold adjoint networkNeighborSum
          rw [← Finset.sum_add_distrib]
          apply Finset.sum_congr rfl
          intro w _
          simp only [Pi.add_apply]
          ring
        · funext v w
          change gradient net (x.1 + y.1) v w = gradient net x.1 v w + gradient net y.1 v w
          simp only [gradient, Pi.add_apply]
          split <;> ring
      map_smul' := by
        intro c x
        apply Prod.ext
        · funext v
          change -adjoint net (c • x.2) v = c * (-adjoint net x.2 v)
          rw [mul_neg]
          apply congrArg Neg.neg
          unfold adjoint networkNeighborSum
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro w _
          simp only [Pi.smul_apply, smul_eq_mul]
          ring
        · funext v w
          change gradient net (c • x.1) v w = c * gradient net x.1 v w
          simp only [gradient, Pi.smul_apply, smul_eq_mul]
          split <;> ring }
  exact A.toContinuousLinearMap

/-- The component equations are the derivative of the full state. -/
theorem evolvesAt_iff_hasDerivAt (x : ℝ → State V) (t : ℝ) :
    EvolvesAt net (fun s => (x s).1) (fun s => (x s).2) t ↔
      HasDerivAt x (evolutionOperator net (x t)) t := by
  constructor
  · rintro ⟨hq, hp⟩
    have hv : HasDerivAt (fun s => (x s).1) (evolutionOperator net (x t)).1 t :=
      hasDerivAt_pi.mpr hq
    have he : HasDerivAt (fun s => (x s).2) (evolutionOperator net (x t)).2 t :=
      hasDerivAt_pi.mpr fun v => hasDerivAt_pi.mpr (hp v)
    exact hv.prodMk he
  · intro h
    have hv : HasDerivAt (fun s => (x s).1) (evolutionOperator net (x t)).1 t := by
      have hd := h.hasFDerivAt.fst.hasDerivAt
      change HasDerivAt _ (((1 : ℝ) • evolutionOperator net (x t)).1) t at hd
      rw [one_smul] at hd
      exact hd
    have he : HasDerivAt (fun s => (x s).2) (evolutionOperator net (x t)).2 t := by
      have hd := h.hasFDerivAt.snd.hasDerivAt
      change HasDerivAt _ (((1 : ℝ) • evolutionOperator net (x t)).2) t at hd
      rw [one_smul] at hd
      exact hd
    exact ⟨hasDerivAt_pi.mp hv, fun v => hasDerivAt_pi.mp (hasDerivAt_pi.mp he v)⟩

/-- The global trajectory from time zero. -/
noncomputable def evolution (x₀ : State V) (t : ℝ) : State V :=
  NormedSpace.exp (t • evolutionOperator net) x₀

@[simp] theorem evolution_zero (x₀ : State V) : evolution net x₀ 0 = x₀ := by
  simp [evolution]

/-- The exponential satisfies both original first-order equations at every real time. -/
theorem evolution_evolvesAt (x₀ : State V) (t : ℝ) :
    EvolvesAt net (fun s => (evolution net x₀ s).1) (fun s => (evolution net x₀ s).2) t := by
  apply (evolvesAt_iff_hasDerivAt net (evolution net x₀) t).mpr
  have h := (hasDerivAt_exp_smul_const' (evolutionOperator net) t).clm_apply
    (hasDerivAt_const t x₀)
  simpa only [map_zero, add_zero] using! h

private theorem state_zero (x : State V) (h : magnitudeSq x.1 x.2 = 0) : x = 0 := by
  unfold magnitudeSq at h
  have hv : 0 ≤ ∑ v, (x.1 v) ^ 2 := by positivity
  have he : 0 ≤ ∑ v, ∑ w, (x.2 v w) ^ 2 := by positivity
  apply Prod.ext
  · funext v
    have hz : (∑ i, (x.1 i) ^ 2) = 0 := by linarith
    have hs := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg (x.1 i))).mp
      hz v (Finset.mem_univ v)
    exact sq_eq_zero_iff.mp hs
  · funext v w
    have hz : (∑ i, ∑ j, (x.2 i j) ^ 2) = 0 := by linarith
    have hr := (Finset.sum_eq_zero_iff_of_nonneg
      (fun i _ => Finset.sum_nonneg (fun j _ => sq_nonneg (x.2 i j)))).mp
      hz v (Finset.mem_univ v)
    have hs := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (x.2 v j))).mp
      hr w (Finset.mem_univ w)
    exact sq_eq_zero_iff.mp hs

/-- Two global solutions agreeing at any one time agree at every time. -/
theorem evolution_unique (x y : ℝ → State V)
    (hx : ∀ t, EvolvesAt net (fun s => (x s).1) (fun s => (x s).2) t)
    (hy : ∀ t, EvolvesAt net (fun s => (y s).1) (fun s => (y s).2) t)
    (t₀ : ℝ) (h₀ : x t₀ = y t₀) : x = y := by
  let d := fun s => x s - y s
  have hd (t : ℝ) : EvolvesAt net (fun s => (d s).1) (fun s => (d s).2) t := by
    apply (evolvesAt_iff_hasDerivAt net d t).mpr
    dsimp only [d]
    rw [map_sub]
    exact ((evolvesAt_iff_hasDerivAt net x t).mp (hx t)).sub
      ((evolvesAt_iff_hasDerivAt net y t).mp (hy t))
  have hz : d t₀ = 0 := sub_eq_zero.mpr h₀
  funext t
  apply sub_eq_zero.mp
  apply state_zero (d t)
  have hc := magnitudeSq_conserved net (fun s => (d s).1) (fun s => (d s).2) hd t₀ t
  rw [hz] at hc
  simpa [magnitudeSq] using hc

/-- Every initial vertex-edge state determines exactly one all-time trajectory. -/
theorem existsUnique_evolution (x₀ : State V) :
    ∃! x : ℝ → State V, x 0 = x₀ ∧
      ∀ t, EvolvesAt net (fun s => (x s).1) (fun s => (x s).2) t := by
  refine ⟨evolution net x₀, ⟨evolution_zero net x₀, evolution_evolvesAt net x₀⟩, ?_⟩
  rintro y ⟨hy, he⟩
  exact evolution_unique net y (evolution net x₀) he (evolution_evolvesAt net x₀)
    0 (hy.trans (evolution_zero net x₀).symm)

end StandingWave.VertexEdge
