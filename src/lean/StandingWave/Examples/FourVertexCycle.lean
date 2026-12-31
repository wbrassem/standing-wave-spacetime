/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Wave.WaveCriterion

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# A regular periodic network without exact graph wave agreement

A unit displacement at vertex 0 has zero graph Laplacian at the opposite
vertex 2. Two walks of length two reach that vertex, one in each direction.
This separates the spatial operators without computing an eigenbasis.
-/

namespace StandingWave.FourVertexCycle

/-- The cycle 0–1–2–3–0, with undirected adjacency modulo four. -/
def network : OscillatorNetwork (Fin 4) where
  adjacent u v := (u.val + 1) % 4 = v.val ∨ (v.val + 1) % 4 = u.val
  symmetric := by
    intro u v h
    exact Or.symm h

/-- Every vertex has exactly two neighbors, including across the wraparound edge. -/
theorem degree_two (v : Fin 4) : networkNeighborCount network v = 2 := by
  have hc : (networkNeighborCount network v : ℝ) =
      networkNeighborSum network v (fun _ => 1) := by
    unfold networkNeighborCount networkNeighborSum
    simp
  have hd : (networkNeighborCount network v : ℝ) = 2 := by
    rw [hc]
    simp only [networkNeighborSum, Finset.sum_filter, Fin.sum_univ_succ]
    fin_cases v <;> norm_num [network]
  exact_mod_cast hd

/-- Unit field at vertex zero and zero elsewhere. -/
noncomputable def pulse (v : Fin 4) : ℝ := if v = 0 then 1 else 0

/-- At the opposite vertex the field and its neighbor sum vanish,
but the two-step sum counts both routes to the source. -/
theorem opposite_sums :
    pulse 2 = 0 ∧ networkNeighborSum network 2 pulse = 0 ∧
      networkTwoStepSum network pulse 2 = 2 := by
  simp only [networkTwoStepSum, networkNeighborSum, Finset.sum_filter,
    Fin.sum_univ_succ]
  norm_num [network, pulse]

/-- Compare the spatial operators on the same field at the same vertex. -/
theorem opposite_operators (κ : ℝ) :
    realNetworkCoupling network κ (realNetworkCoupling network κ pulse) 2 =
      2 * κ ^ 2 ∧ networkLaplacian network pulse 2 = 0 := by
  obtain ⟨hv, hn, ht⟩ := opposite_sums
  constructor
  · rw [realNetworkCoupling_sq_apply, hv, hn, ht]
    ring
  · simp only [networkLaplacian, hv, hn, mul_zero, sub_zero]

/-- No real coupling and wave coefficient give equality on all fields,
even though this finite cycle is regular and has no endpoints. -/
theorem no_wave_agreement (κ b : ℝ) : ¬ networkWaveAgreement network κ b := by
  intro ha
  obtain ⟨hv, hn, ht⟩ := opposite_sums
  have hz := ha.twoStep_zero pulse 2 hv hn
  rw [ht] at hz
  norm_num at hz

end StandingWave.FourVertexCycle
