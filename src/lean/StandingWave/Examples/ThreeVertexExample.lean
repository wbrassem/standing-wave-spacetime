/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Cayley.MidpointEvolution

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# An exact two-hop response on three vertices

On the chain 0–1–2, start with unit q at vertex 0 and zero elsewhere.
Set the coupling to one. At vertex 2 the q coordinate is zero after
one generator application and −1 after two. A single midpoint update
with step parameter one gives q = −24/205 at that same vertex.

For arbitrary real h, the p coordinate at vertex 2 is

    4 h³ (h² + 12) / ((h² + 4) (h⁴ + 24 h² + 16)).

This coordinate witnesses a response for every nonzero h, including
h = ±2 where the q coordinate vanishes. We verify the rational formulas
directly in the midpoint equation and use uniqueness to identify the
endpoint. No series convergence condition enters the proof.

The example rules out a universal one-hop support bound for a single
midpoint update. It assigns no physical duration to that update.
-/

namespace StandingWave

section ThreeVertexChain

/-- The undirected chain on three vertices with consecutive indices adjacent. -/
def exampleChain :
    OscillatorNetwork (Fin 3) where
  adjacent u v :=
    u.val + 1 = v.val ∨ v.val + 1 = u.val
  symmetric := by
    intro u v h
    rcases h with h | h
    · exact Or.inr h
    · exact Or.inl h

/-- The initial configuration has unit q at vertex 0 and all other coordinates zero. -/
def exampleInitial :
    OscillatorConfiguration (Fin 3) :=
  fun v =>
    if v = 0 then ⟨1, 0⟩
    else ⟨0, 0⟩

/-- At vertex 2 the q coordinate of the first generator application is zero,
while the second application gives −1. -/
theorem exampleGenerator_two_hop :
    (symmetric_network_generator
      exampleChain 1 exampleInitial 2).q = 0
    ∧
    (symmetric_network_generator
      exampleChain 1
      (symmetric_network_generator
        exampleChain 1 exampleInitial) 2).q = -1 := by
  constructor <;>
    norm_num [
      symmetric_network_generator,
      exampleChain,
      exampleInitial,
      Fin.sum_univ_succ
    ]

end ThreeVertexChain

section UnitStepExample

/-- The six proposed coordinates for coupling one and step parameter one. -/
private noncomputable def exampleCandidate :
    OscillatorConfiguration (Fin 3) :=
  fun v =>
    if v = 0 then
      ⟨(99 : ℝ) / 205, (-112 : ℝ) / 205⟩
    else if v = 1 then
      ⟨(-80 : ℝ) / 205, (-100 : ℝ) / 205⟩
    else
      ⟨(-24 : ℝ) / 205, (52 : ℝ) / 205⟩

/-- Verify the unit-step midpoint equation by exact rational arithmetic. -/
private theorem exampleCandidate_satisfies :
    ∀ v : Fin 3,
      (exampleCandidate v).q -
          (exampleInitial v).q =
        (1 : ℝ) *
          (symmetric_network_generator
            exampleChain 1
            (oscillator_configuration_midpoint
              exampleInitial exampleCandidate) v).q
      ∧
      (exampleCandidate v).p -
          (exampleInitial v).p =
        (1 : ℝ) *
          (symmetric_network_generator
            exampleChain 1
            (oscillator_configuration_midpoint
              exampleInitial exampleCandidate) v).p := by
  intro v
  fin_cases v <;>
    constructor <;>
    norm_num [
      symmetric_network_generator,
      oscillator_configuration_midpoint,
      exampleChain,
      exampleInitial,
      exampleCandidate,
      Fin.sum_univ_succ
    ]

/-- Uniqueness identifies the unit-step update with the rational candidate. -/
private theorem exampleCayley_exact :
    symmetric_network_midpoint_update
      exampleChain 1 1 exampleInitial =
    exampleCandidate := by
  symm
  exact symmetric_network_midpoint_unique
    exampleChain 1 1
    exampleInitial
    exampleCandidate
    (symmetric_network_midpoint_update
      exampleChain 1 1 exampleInitial)
    exampleCandidate_satisfies
    (symmetric_network_midpoint_update_satisfies
      exampleChain 1 1 exampleInitial)

/-- At unit step the nonadjacent vertex has q coordinate −24/205. -/
theorem exampleCayley_two_hop_response :
    (symmetric_network_midpoint_update
      exampleChain 1 1 exampleInitial 2).q =
        (-24 : ℝ) / 205 := by
  rw [exampleCayley_exact]
  norm_num [exampleCandidate]

/-- Vertex 2 starts at zero and is nonadjacent to vertex 0, yet its q coordinate
is nonzero after the unit-step update. -/
theorem exampleCayley_nonadjacent_response :
    ¬ exampleChain.adjacent
        (0 : Fin 3) (2 : Fin 3)
    ∧ exampleInitial 2 = ⟨0, 0⟩
    ∧ (symmetric_network_midpoint_update
        exampleChain 1 1 exampleInitial 2).q ≠ 0 := by
  constructor
  · norm_num [exampleChain]
  constructor
  · rfl
  · rw [exampleCayley_two_hop_response]
    norm_num

end UnitStepExample

section ParametricExample

/-- The common denominator of the six endpoint coordinates at coupling one. -/
def exampleStepDenominator (h : ℝ) : ℝ :=
  (h ^ 2 + 4) * (h ^ 4 + 24 * h ^ 2 + 16)

/-- The common denominator is positive for every real step parameter. -/
theorem exampleStepDenominator_pos (h : ℝ) :
    0 < exampleStepDenominator h := by
  unfold exampleStepDenominator
  positivity

/-- The proposed endpoint as a rational function of h at each vertex. -/
noncomputable def exampleCandidateAtStep
    (h : ℝ) : OscillatorConfiguration (Fin 3) :=
  let D := exampleStepDenominator h
  fun v =>
    if v = 0 then
      ⟨-((h ^ 2 - 4) *
          (h ^ 4 + 16 * h ^ 2 + 16)) / D,
       -(16 * h * (3 * h ^ 2 + 4)) / D⟩
    else if v = 1 then
      ⟨-(16 * h ^ 2 * (h ^ 2 + 4)) / D,
       -(4 * h * (h ^ 2 + 4) ^ 2) / D⟩
    else
      ⟨(8 * h ^ 2 * (h ^ 2 - 4)) / D,
       (4 * h ^ 3 * (h ^ 2 + 12)) / D⟩

/-- At h = 1 the parametric formula agrees with the independently verified candidate. -/
private theorem exampleCandidateAtStep_one :
    exampleCandidateAtStep 1 = exampleCandidate := by
  funext v
  fin_cases v <;>
    apply OscillatorState.ext <;>
    norm_num [
      exampleCandidateAtStep,
      exampleStepDenominator,
      exampleCandidate
    ]

/-- Check all six midpoint equations for arbitrary real h by clearing the
nonzero factors of the denominator and proving polynomial identities. -/
private theorem exampleCandidateAtStep_satisfies
    (h : ℝ) :
    ∀ v : Fin 3,
      (exampleCandidateAtStep h v).q -
          (exampleInitial v).q =
        h *
          (symmetric_network_generator
            exampleChain 1
            (oscillator_configuration_midpoint
              exampleInitial
              (exampleCandidateAtStep h)) v).q
      ∧
      (exampleCandidateAtStep h v).p -
          (exampleInitial v).p =
        h *
          (symmetric_network_generator
            exampleChain 1
            (oscillator_configuration_midpoint
              exampleInitial
              (exampleCandidateAtStep h)) v).p := by
  have hA : h ^ 2 + (4 : ℝ) ≠ 0 := by
    positivity
  have hB :
      h ^ 4 + 24 * h ^ 2 + (16 : ℝ) ≠ 0 := by
    positivity
  intro v
  fin_cases v <;>
    constructor <;>
    norm_num [
      symmetric_network_generator,
      oscillator_configuration_midpoint,
      exampleChain,
      exampleInitial,
      exampleCandidateAtStep,
      exampleStepDenominator,
      Fin.sum_univ_succ
    ] <;>
    field_simp [hA, hB] <;>
    ring

/-- For every real h the explicit rational formula gives the unique midpoint update. -/
theorem exampleCayleyAtStep_exact
    (h : ℝ) :
    symmetric_network_midpoint_update
      exampleChain 1 h exampleInitial =
    exampleCandidateAtStep h := by
  exact symmetric_network_midpoint_unique
    exampleChain 1 h
    exampleInitial
    (symmetric_network_midpoint_update
      exampleChain 1 h exampleInitial)
    (exampleCandidateAtStep h)
    (symmetric_network_midpoint_update_satisfies
      exampleChain 1 h exampleInitial)
    (exampleCandidateAtStep_satisfies h)

/-- At vertex 2 the p component is nonzero for every nonzero h because its
numerator is 4 h³ (h² + 12) and the denominator is positive. -/
theorem exampleCayleyAtStep_two_hop_nonzero
    (h : ℝ)
    (hh : h ≠ 0) :
    (symmetric_network_midpoint_update
      exampleChain 1 h exampleInitial 2).p ≠ 0 := by
  rw [exampleCayleyAtStep_exact h]
  change
    (4 * h ^ 3 * (h ^ 2 + 12) /
      exampleStepDenominator h : ℝ) ≠ 0
  apply div_ne_zero
  · apply mul_ne_zero
    · exact mul_ne_zero
        (by norm_num)
        (pow_ne_zero 3 hh)
    · positivity
  · exact ne_of_gt (exampleStepDenominator_pos h)

/-- Every nonzero step takes the initially zero state at vertex 2 to a nonzero
state, even though vertices 0 and 2 are nonadjacent. -/
theorem exampleCayleyAtStep_nonlocal_response
    (h : ℝ)
    (hh : h ≠ 0) :
    ¬ exampleChain.adjacent
        (0 : Fin 3) (2 : Fin 3)
    ∧ exampleInitial 2 =
        (⟨0, 0⟩ : OscillatorState)
    ∧ symmetric_network_midpoint_update
        exampleChain 1 h exampleInitial 2 ≠
        (⟨0, 0⟩ : OscillatorState) := by
  constructor
  · norm_num [exampleChain]
  constructor
  · rfl
  · intro hz
    apply exampleCayleyAtStep_two_hop_nonzero h hh
    have hp := congrArg OscillatorState.p hz
    simpa using hp

end ParametricExample

end StandingWave
