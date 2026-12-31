/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Generator.GeneratorAnalysis

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Finite periodic chains

Vertices are residues represented by Fin N. For N ≥ 3 the two directions
give distinct neighbors. For N = 1 or 2 they coincide and adjacency counts
the common neighbor once. No spatial scale or evolution law is specified.
-/

namespace StandingWave.PeriodicChain

/-- Join successive residues, including the last and first, in both directions. -/
def network (N : ℕ) : OscillatorNetwork (Fin N) where
  adjacent u v := (u.val + 1) % N = v.val ∨ (v.val + 1) % N = u.val
  symmetric := by
    intro u v h
    exact Or.symm h

variable {N : ℕ}

/-- One step forward with periodic wraparound. -/
def forward (v : Fin N) : Fin N :=
  ⟨(v.val + 1) % N,
    Nat.mod_lt _ (lt_of_le_of_lt (Nat.zero_le v.val) v.isLt)⟩

/-- One step backward with periodic wraparound. -/
def backward (v : Fin N) : Fin N :=
  ⟨if v.val = 0 then N - 1 else v.val - 1, by split <;> omega⟩

/-- Expose the wraparound case for index arithmetic. -/
theorem forward_val (v : Fin N) :
    (forward v).val = if v.val + 1 < N then v.val + 1 else 0 := by
  change (v.val + 1) % N = _
  split
  · exact Nat.mod_eq_of_lt (by assumption)
  · rw [show v.val + 1 = N by omega, Nat.mod_self]

/-- A forward step from w reaches v exactly when w is the predecessor of v. -/
theorem forward_eq_iff (w v : Fin N) :
    forward w = v ↔ w = backward v := by
  simp only [Fin.ext_iff, forward_val, backward]
  split_ifs <;> omega

/-- Each adjacency is a single step in one of the two directions. -/
theorem adjacent_iff (v w : Fin N) :
    (network N).adjacent v w ↔ w = forward v ∨ w = backward v := by
  change (forward v).val = w.val ∨ (forward w).val = v.val ↔ _
  rw [← Fin.ext_iff, ← Fin.ext_iff, forward_eq_iff w v]
  exact or_congr eq_comm Iff.rfl

/-- The two directions lead to distinct neighbors for N ≥ 3. -/
theorem directions_ne (hN : 3 ≤ N) (v : Fin N) : forward v ≠ backward v := by
  intro h
  simp only [Fin.ext_iff, forward_val, backward] at h
  split_ifs at h <;> omega

open scoped Classical in
/-- The neighbor set before evaluating a field or counting vertices. -/
theorem neighbors (v : Fin N) :
    (Finset.univ.filter fun w => (network N).adjacent v w) =
      {forward v, backward v} := by
  ext w
  simp [adjacent_iff]

/-- The periodic chain is regular of degree two for N ≥ 3. -/
theorem degree_two (hN : 3 ≤ N) (v : Fin N) :
    networkNeighborCount (network N) v = 2 := by
  unfold networkNeighborCount
  rw [neighbors]
  simp [directions_ne hN v]

/-- Adjacency adds the two shifted values of a real field. -/
theorem neighbor_sum (hN : 3 ≤ N) (f : Fin N → ℝ) (v : Fin N) :
    networkNeighborSum (network N) v f = f (forward v) + f (backward v) := by
  unfold networkNeighborSum
  rw [neighbors]
  simp [directions_ne hN v]

end StandingWave.PeriodicChain
