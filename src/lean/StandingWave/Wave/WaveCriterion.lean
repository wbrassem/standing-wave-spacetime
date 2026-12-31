/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Wave.GraphLaplacian

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Exact agreement with the scalar graph wave operator

Compare H² with bL on every real field. A physical wave comparison would
use a positive coefficient b. Keeping b arbitrary also tests degeneracies.
The comparison concerns accelerations. Initial velocities of the two
oscillator coordinates still have to satisfy the first-order system.
-/

namespace StandingWave

variable {V : Type*} [Fintype V]

/-- The spatial operator of the oscillator equation equals b times the
combinatorial Laplacian on all real fields. -/
def networkWaveAgreement (network : OscillatorNetwork V) (κ b : ℝ) : Prop :=
  ∀ (f : V → ℝ) (v : V),
    realNetworkCoupling network κ (realNetworkCoupling network κ f) v =
      b * networkLaplacian network f v

/-- Summing Hf weights each input by one plus κ times its neighbor count. -/
theorem realNetworkCoupling_sum (network : OscillatorNetwork V)
    (κ : ℝ) (f : V → ℝ) :
    (∑ v, realNetworkCoupling network κ f v) =
      ∑ v, (1 + κ * networkNeighborCount network v) * f v := by
  unfold realNetworkCoupling
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, networkNeighborSum_sum_eq,
    Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro v _
  ring

/-- On the constant unit field, the sum of H² is a sum of squares.
Symmetric adjacency enters through the neighbor sum identity. -/
theorem realNetworkCoupling_sq_sum_one (network : OscillatorNetwork V) (κ : ℝ) :
    (∑ v, realNetworkCoupling network κ
      (realNetworkCoupling network κ (fun _ => 1)) v) =
      ∑ v, (1 + κ * networkNeighborCount network v) ^ 2 := by
  rw [realNetworkCoupling_sum]
  apply Finset.sum_congr rfl
  intro v _
  have h : networkNeighborSum network v (fun _ => 1) =
      (networkNeighborCount network v : ℝ) := by
    unfold networkNeighborSum networkNeighborCount
    simp
  unfold realNetworkCoupling
  rw [h, pow_two]

/-- Since L annihilates constants, exact agreement forces the same
coupling condition at every vertex, even without assuming regularity. -/
theorem networkWaveAgreement.tuning
    {network : OscillatorNetwork V} {κ b : ℝ}
    (ha : networkWaveAgreement network κ b) (v : V) :
    1 + κ * networkNeighborCount network v = 0 := by
  have hs := realNetworkCoupling_sq_sum_one network κ
  simp only [ha (fun _ => 1), networkLaplacian_const, mul_zero,
    Finset.sum_const_zero] at hs
  have hn : ∀ w ∈ (Finset.univ : Finset V),
      0 ≤ (1 + κ * networkNeighborCount network w) ^ 2 :=
    fun _ _ => sq_nonneg _
  have hv := (Finset.sum_eq_zero_iff_of_nonneg hn).mp hs.symm v (Finset.mem_univ v)
  exact sq_eq_zero_iff.mp hv

private theorem equal_degree_of_tuning (network : OscillatorNetwork V) (κ : ℝ)
    (ht : ∀ w, 1 + κ * networkNeighborCount network w = 0) (v w : V) :
    networkNeighborCount network v = networkNeighborCount network w := by
  have hk : κ ≠ 0 := by
    intro h
    have hv := ht v
    rw [h, zero_mul, add_zero] at hv
    exact one_ne_zero hv
  have he : (networkNeighborCount network v : ℝ) = networkNeighborCount network w :=
    mul_left_cancel₀ hk (add_left_cancel ((ht v).trans (ht w).symm))
  exact_mod_cast he

/-- Any two vertices must have equal degree, even across components. -/
theorem networkWaveAgreement.equal_degree
    {network : OscillatorNetwork V} {κ b : ℝ}
    (ha : networkWaveAgreement network κ b) (v w : V) :
    networkNeighborCount network v = networkNeighborCount network w :=
  equal_degree_of_tuning network κ ha.tuning v w

/-- Once tuned, the squared operator is exactly κ² times the squared Laplacian. -/
theorem realNetworkCoupling_sq_tuned (network : OscillatorNetwork V) (κ : ℝ)
    (ht : ∀ w, 1 + κ * networkNeighborCount network w = 0)
    (f : V → ℝ) (v : V) :
    realNetworkCoupling network κ (realNetworkCoupling network κ f) v =
      κ ^ 2 * networkLaplacian network (networkLaplacian network f) v := by
  have he (w : V) (_ : network.adjacent v w) :
      networkNeighborCount network w = networkNeighborCount network v :=
    equal_degree_of_tuning network κ ht w v
  rw [realNetworkCoupling_sq_laplacian, networkDegreeCorrection_zero network f v he, ht v]
  ring

/-- Exact agreement requires both tuning and a quadratic identity for L. -/
theorem networkWaveAgreement_iff (network : OscillatorNetwork V) (κ b : ℝ) :
    networkWaveAgreement network κ b ↔
      (∀ v, 1 + κ * networkNeighborCount network v = 0) ∧
      ∀ (f : V → ℝ) (v : V),
        κ ^ 2 * networkLaplacian network (networkLaplacian network f) v =
          b * networkLaplacian network f v := by
  constructor
  · intro ha
    refine ⟨ha.tuning, ?_⟩
    intro f v
    exact (realNetworkCoupling_sq_tuned network κ ha.tuning f v).symm.trans (ha f v)
  · rintro ⟨ht, hl⟩ f v
    exact (realNetworkCoupling_sq_tuned network κ ht f v).trans (hl f v)

/-- Under operator agreement the scalar equation takes the graph wave form. -/
theorem network_second_order_at.wave
    {network : OscillatorNetwork V} {κ b : ℝ} {u : ℝ → V → ℝ} {t : ℝ}
    (hu : network_second_order_at network κ u t)
    (ha : networkWaveAgreement network κ b) (v : V) :
    deriv (deriv (fun s => u s v)) t + b * networkLaplacian network (u t) v = 0 := by
  rw [← ha (u t) v]
  exact hu.equation v

/-- Under exact wave agreement, a zero local value and zero neighbor
sum force the two-step sum to vanish as well. The tuning condition
rules out zero coupling whenever a test vertex is available. -/
theorem networkWaveAgreement.twoStep_zero
    {network : OscillatorNetwork V} {κ b : ℝ}
    (ha : networkWaveAgreement network κ b) (f : V → ℝ) (v : V)
    (hv : f v = 0) (hn : networkNeighborSum network v f = 0) :
    networkTwoStepSum network f v = 0 := by
  have hk : κ ≠ 0 := by
    intro h
    have ht := ha.tuning v
    rw [h, zero_mul, add_zero] at ht
    exact one_ne_zero ht
  have he := ha f v
  rw [realNetworkCoupling_sq_apply] at he
  have hz : κ ^ 2 * networkTwoStepSum network f v = 0 := by
    simpa only [networkLaplacian, hv, hn, mul_zero, zero_add, sub_zero] using he
  exact (mul_eq_zero.mp hz).resolve_left (pow_ne_zero 2 hk)

end StandingWave
