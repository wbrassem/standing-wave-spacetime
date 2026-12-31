/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Generator.GeneratorAnalysis
import StandingWave.Complex.SchrodingerCorrespondence

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Second derivatives of finite network trajectories

Differentiate the existing real generator equations on a fixed network.
Both coordinates have acceleration −H² applied to their own field, where
H = I + κA. No graph Laplacian or spatial metric is assumed.
-/

namespace StandingWave

variable {V : Type*} [Fintype V]

/-- The real spatial operator H used by both generator coordinates. -/
noncomputable def realNetworkCoupling (network : OscillatorNetwork V)
    (κ : ℝ) (f : V → ℝ) (v : V) : ℝ :=
  f v + κ * networkNeighborSum network v f

/-- Negating the field negates its coupled value. -/
theorem realNetworkCoupling_neg (network : OscillatorNetwork V)
    (κ : ℝ) (f : V → ℝ) (v : V) :
    realNetworkCoupling network κ (fun w => -f w) v =
      -realNetworkCoupling network κ f v := by
  unfold realNetworkCoupling networkNeighborSum
  rw [Finset.sum_neg_distrib, mul_neg]
  ring

/-- A fixed finite adjacency sum can be differentiated term by term. -/
theorem networkNeighborSum_hasDerivAt (network : OscillatorNetwork V)
    (f : ℝ → V → ℝ) (g : V → ℝ) (t : ℝ)
    (hf : ∀ w, HasDerivAt (fun s => f s w) (g w) t) (v : V) :
    HasDerivAt (fun s => networkNeighborSum network v (f s))
      (networkNeighborSum network v g) t := by
  classical
  unfold networkNeighborSum
  exact HasDerivAt.fun_sum
    (u := (Finset.univ : Finset V).filter (fun w => network.adjacent v w))
    (A := fun w s => f s w) (A' := g) (fun w _ => hf w)

/-- Time differentiation commutes with the fixed real spatial operator. -/
theorem realNetworkCoupling_hasDerivAt (network : OscillatorNetwork V)
    (κ : ℝ) (f : ℝ → V → ℝ) (g : V → ℝ) (t : ℝ)
    (hf : ∀ w, HasDerivAt (fun s => f s w) (g w) t) (v : V) :
    HasDerivAt (fun s => realNetworkCoupling network κ (f s) v)
      (realNetworkCoupling network κ g v) t := by
  unfold realNetworkCoupling
  exact (hf v).add ((networkNeighborSum_hasDerivAt network f g t hf v).const_mul κ)

/-- Express the original first derivatives using the single operator H. -/
theorem network_generator_evolution_at.coupled
    {network : OscillatorNetwork V} {κ : ℝ} {X : ℝ → OscillatorConfiguration V}
    {t : ℝ} (hx : network_generator_evolution_at network κ X t) (v : V) :
    HasDerivAt (fun s => (X s v).q)
      (realNetworkCoupling network κ (fun w => (X t w).p) v) t ∧
    HasDerivAt (fun s => (X s v).p)
      (-realNetworkCoupling network κ (fun w => (X t w).q) v) t := by
  classical
  simpa only [symmetric_network_generator, realNetworkCoupling,
    networkNeighborSum, Finset.sum_filter] using! hx v

/-- Every global first-order solution has both second derivatives.
Each coordinate satisfies the same second-order equation. -/
theorem network_generator_second_derivatives (network : OscillatorNetwork V)
    (κ : ℝ) (X : ℝ → OscillatorConfiguration V)
    (hx : ∀ s, network_generator_evolution_at network κ X s) (t : ℝ) (v : V) :
    HasDerivAt (deriv (fun s => (X s v).q))
      (-realNetworkCoupling network κ
        (realNetworkCoupling network κ (fun w => (X t w).q)) v) t ∧
    HasDerivAt (deriv (fun s => (X s v).p))
      (-realNetworkCoupling network κ
        (realNetworkCoupling network κ (fun w => (X t w).p)) v) t := by
  have hq : deriv (fun s => (X s v).q) =
      fun s => realNetworkCoupling network κ (fun w => (X s w).p) v :=
    funext fun s => ((hx s).coupled v).1.deriv
  have hp : deriv (fun s => (X s v).p) =
      fun s => -realNetworkCoupling network κ (fun w => (X s w).q) v :=
    funext fun s => ((hx s).coupled v).2.deriv
  rw [hq, hp]
  constructor
  · have hd := realNetworkCoupling_hasDerivAt network κ (fun s w => (X s w).p)
      (fun w => -realNetworkCoupling network κ (fun u => (X t u).q) w)
      t (fun w => ((hx t).coupled w).2) v
    rw [realNetworkCoupling_neg] at hd
    exact hd
  · exact (realNetworkCoupling_hasDerivAt network κ (fun s w => (X s w).q)
      (realNetworkCoupling network κ (fun u => (X t u).p))
      t (fun w => ((hx t).coupled w).1) v).neg

/-- The second-order equation for a real field at time t. Require the
first derivative to exist as well, since Lean's deriv is total. -/
def network_second_order_at (network : OscillatorNetwork V)
    (κ : ℝ) (u : ℝ → V → ℝ) (t : ℝ) : Prop :=
  ∀ v, DifferentiableAt ℝ (fun s => u s v) t ∧
    HasDerivAt (deriv (fun s => u s v))
      (-realNetworkCoupling network κ (realNetworkCoupling network κ (u t)) v) t

/-- The acceleration plus the squared spatial operator vanishes at each vertex. -/
theorem network_second_order_at.equation
    {network : OscillatorNetwork V} {κ : ℝ} {u : ℝ → V → ℝ} {t : ℝ}
    (hu : network_second_order_at network κ u t) (v : V) :
    deriv (deriv (fun s => u s v)) t +
      realNetworkCoupling network κ (realNetworkCoupling network κ (u t)) v = 0 := by
  rw [(hu v).2.deriv, neg_add_cancel]

/-- Both coordinates solve the same scalar equation. The original
first-order system also constrains their velocities relative to one another. -/
theorem network_generator_second_order (network : OscillatorNetwork V)
    (κ : ℝ) (X : ℝ → OscillatorConfiguration V)
    (hx : ∀ s, network_generator_evolution_at network κ X s) (t : ℝ) :
    network_second_order_at network κ (fun s v => (X s v).q) t ∧
    network_second_order_at network κ (fun s v => (X s v).p) t := by
  have hd := network_generator_second_derivatives network κ X hx t
  exact ⟨fun v => ⟨((hx t) v).1.differentiableAt, (hd v).1⟩,
    fun v => ⟨((hx t) v).2.differentiableAt, (hd v).2⟩⟩

/-- Apply adjacency twice. Each two-step walk contributes the field at
its endpoint, including walks returning to the starting vertex. -/
noncomputable def networkTwoStepSum (network : OscillatorNetwork V)
    (f : V → ℝ) (v : V) : ℝ :=
  networkNeighborSum network v (fun w => networkNeighborSum network w f)

/-- A unit source contributes once to its own two-step sum for each
neighbor. Symmetry supplies the return edge, including for a self-loop. -/
theorem networkTwoStepSum_return [DecidableEq V] (network : OscillatorNetwork V)
    (v : V) :
    networkTwoStepSum network (fun u => if u = v then 1 else 0) v =
      (networkNeighborCount network v : ℝ) := by
  classical
  unfold networkTwoStepSum networkNeighborSum networkNeighborCount
  calc
    _ = ∑ _w ∈ (Finset.univ : Finset V).filter (fun w => network.adjacent v w),
        (1 : ℝ) := by
      apply Finset.sum_congr rfl
      intro w hw
      have hback := network.symmetric v w (Finset.mem_filter.mp hw).2
      rw [Finset.sum_ite_eq']
      simp [hback]
    _ = _ := by simp

/-- Summing a coupled field contributes one adjacency sum and one
coupling-weighted two-step sum. -/
theorem networkNeighborSum_realNetworkCoupling (network : OscillatorNetwork V)
    (κ : ℝ) (f : V → ℝ) (v : V) :
    networkNeighborSum network v (realNetworkCoupling network κ f) =
      networkNeighborSum network v f + κ * networkTwoStepSum network f v := by
  unfold realNetworkCoupling networkTwoStepSum networkNeighborSum
  rw [Finset.sum_add_distrib, Finset.mul_sum]

/-- The squared spatial operator is I + 2κA + κ²A² on any finite network. -/
theorem realNetworkCoupling_sq_apply (network : OscillatorNetwork V)
    (κ : ℝ) (f : V → ℝ) (v : V) :
    realNetworkCoupling network κ (realNetworkCoupling network κ f) v =
      f v + 2 * κ * networkNeighborSum network v f +
        κ ^ 2 * networkTwoStepSum network f v := by
  change realNetworkCoupling network κ f v +
    κ * networkNeighborSum network v (realNetworkCoupling network κ f) = _
  rw [networkNeighborSum_realNetworkCoupling]
  unfold realNetworkCoupling
  ring

/-- The scalar equation split into the local field and the contributions
of walks of lengths one and two. The three terms can overlap in support. -/
theorem network_second_order_at.expanded
    {network : OscillatorNetwork V} {κ : ℝ} {u : ℝ → V → ℝ} {t : ℝ}
    (hu : network_second_order_at network κ u t) (v : V) :
    deriv (deriv (fun s => u s v)) t + u t v +
      2 * κ * networkNeighborSum network v (u t) +
      κ ^ 2 * networkTwoStepSum network (u t) v = 0 := by
  have h := hu.equation v
  rw [realNetworkCoupling_sq_apply] at h
  simpa only [add_assoc] using h

end StandingWave
