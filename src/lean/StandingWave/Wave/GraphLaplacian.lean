/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Wave.SecondOrder

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# The graph Laplacian in the second-order network equation

Use the sign convention L = D − A. The neighbor count includes a loop once,
so its two contributions to L cancel. At a vertex v, replacing D by the
scalar degree at v before squaring H would omit a term on irregular graphs.
-/

namespace StandingWave

variable {V : Type*} [Fintype V]

/-- The combinatorial Laplacian of a real field. -/
noncomputable def networkLaplacian (network : OscillatorNetwork V)
    (f : V → ℝ) (v : V) : ℝ :=
  (networkNeighborCount network v : ℝ) * f v - networkNeighborSum network v f

/-- Each neighbor contributes the difference from its value to the local value. -/
theorem networkLaplacian_eq_sum (network : OscillatorNetwork V)
    (f : V → ℝ) (v : V) :
    networkLaplacian network f v =
      networkNeighborSum network v (fun w => f v - f w) := by
  unfold networkLaplacian networkNeighborCount networkNeighborSum
  rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]

/-- Constant fields lie in the kernel, including on irregular networks. -/
theorem networkLaplacian_const (network : OscillatorNetwork V) (c : ℝ) (v : V) :
    networkLaplacian network (fun _ => c) v = 0 := by
  rw [networkLaplacian_eq_sum]
  simp [networkNeighborSum]

/-- The difference AD − DA, evaluated at v. Cast both counts before
subtracting so that a lower degree contributes a negative difference. -/
noncomputable def networkDegreeCorrection (network : OscillatorNetwork V)
    (f : V → ℝ) (v : V) : ℝ :=
  networkNeighborSum network v (fun w =>
    ((networkNeighborCount network w : ℝ) - networkNeighborCount network v) * f w)

/-- Equal degree across every edge incident to v suffices for cancellation. -/
theorem networkDegreeCorrection_zero (network : OscillatorNetwork V)
    (f : V → ℝ) (v : V)
    (he : ∀ w, network.adjacent v w →
      networkNeighborCount network w = networkNeighborCount network v) :
    networkDegreeCorrection network f v = 0 := by
  classical
  unfold networkDegreeCorrection networkNeighborSum
  apply Finset.sum_eq_zero
  intro w hw
  rw [he w (Finset.mem_filter.mp hw).2, sub_self, zero_mul]

/-- Recover A² from L², the values at v and the degree differences along edges. -/
theorem networkTwoStepSum_laplacian (network : OscillatorNetwork V)
    (f : V → ℝ) (v : V) :
    networkTwoStepSum network f v =
      (networkNeighborCount network v : ℝ) ^ 2 * f v -
      2 * (networkNeighborCount network v : ℝ) * networkLaplacian network f v +
      networkLaplacian network (networkLaplacian network f) v +
      networkDegreeCorrection network f v := by
  unfold networkTwoStepSum networkLaplacian networkDegreeCorrection networkNeighborSum
  simp only [sub_mul, Finset.sum_sub_distrib, ← Finset.mul_sum]
  ring

/-- Exact decomposition of H² for an arbitrary finite network. -/
theorem realNetworkCoupling_sq_laplacian (network : OscillatorNetwork V)
    (κ : ℝ) (f : V → ℝ) (v : V) :
    realNetworkCoupling network κ (realNetworkCoupling network κ f) v =
      (1 + κ * networkNeighborCount network v) ^ 2 * f v -
      2 * κ * (1 + κ * networkNeighborCount network v) * networkLaplacian network f v +
      κ ^ 2 * networkLaplacian network (networkLaplacian network f) v +
      κ ^ 2 * networkDegreeCorrection network f v := by
  rw [realNetworkCoupling_sq_apply, networkTwoStepSum_laplacian]
  unfold networkLaplacian
  ring

/-- Both generator coordinates satisfy this equation with the local degree. -/
theorem network_second_order_at.laplacian
    {network : OscillatorNetwork V} {κ : ℝ} {u : ℝ → V → ℝ} {t : ℝ}
    (hu : network_second_order_at network κ u t) (v : V) :
    deriv (deriv (fun s => u s v)) t +
      (1 + κ * networkNeighborCount network v) ^ 2 * u t v -
      2 * κ * (1 + κ * networkNeighborCount network v) * networkLaplacian network (u t) v +
      κ ^ 2 * networkLaplacian network (networkLaplacian network (u t)) v +
      κ ^ 2 * networkDegreeCorrection network (u t) v = 0 := by
  have h := hu.equation v
  rw [realNetworkCoupling_sq_laplacian] at h
  linarith only [h]

/-- At uniform degree d the spatial operator is a quadratic polynomial in L. -/
theorem network_second_order_at.laplacian_regular
    {network : OscillatorNetwork V} {κ : ℝ} {u : ℝ → V → ℝ} {t : ℝ}
    (hu : network_second_order_at network κ u t) (d : ℕ)
    (hd : ∀ w, networkNeighborCount network w = d) (v : V) :
    deriv (deriv (fun s => u s v)) t +
      (1 + κ * d) ^ 2 * u t v -
      2 * κ * (1 + κ * d) * networkLaplacian network (u t) v +
      κ ^ 2 * networkLaplacian network (networkLaplacian network (u t)) v = 0 := by
  have h := hu.laplacian v
  rw [networkDegreeCorrection_zero network (u t) v
    (fun w _ => (hd w).trans (hd v).symm), hd v, mul_zero, add_zero] at h
  exact h

end StandingWave
