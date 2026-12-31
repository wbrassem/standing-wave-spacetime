/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Complex.ComplexInterference
import StandingWave.Complex.SchrodingerEigenmode
import StandingWave.Examples.ThreeVertexExample

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# A persistent interference node on the chain 0–1–2

At coupling √2 / 2 the three frequencies are 0, 1 and 2. Two explicit
solutions start at opposite ends with amplitudes 1 and −1. At the center
they cancel for every real parameter value, although at π / 2 each
contribution has squared magnitude 1 / 2.
-/

namespace StandingWave

namespace ChainInterference

/-- Choose a coupling making the two shifted frequencies integers. -/
noncomputable def coupling : ℝ := Real.sqrt 2 / 2

private theorem coupling_sq_real : coupling ^ 2 = 1 / 2 := by
  unfold coupling
  rw [div_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
  norm_num

theorem coupling_sq : (coupling : ℂ) ^ 2 = 1 / 2 := by
  rw [← Complex.ofReal_pow, coupling_sq_real]
  norm_num

/-- Frequency-zero component with endpoint amplitude a / 4. -/
noncomputable def low (a : ℂ) : Fin 3 → ℂ :=
  fun v => if v = 1 then -(coupling : ℂ) * a / 2 else a / 4

/-- Frequency-two component with endpoint amplitude a / 4. -/
noncomputable def high (a : ℂ) : Fin 3 → ℂ :=
  fun v => if v = 1 then (coupling : ℂ) * a / 2 else a / 4

/-- Frequency-one component antisymmetric in the endpoints. -/
noncomputable def oddMode : Fin 3 → ℂ :=
  fun v => if v = 0 then 1 / 2 else if v = 1 then 0 else -1 / 2

theorem low_eigen (a : ℂ) (v : Fin 3) :
    complex_network_coupling exampleChain coupling (low a) v = 0 * low a v := by
  fin_cases v <;> norm_num [complex_network_coupling, complex_network_adjacency,
    exampleChain, Fin.sum_univ_succ, low]
  all_goals first | ring1 | linear_combination (-a / 2) * coupling_sq

theorem high_eigen (a : ℂ) (v : Fin 3) :
    complex_network_coupling exampleChain coupling (high a) v = 2 * high a v := by
  fin_cases v <;> norm_num [complex_network_coupling, complex_network_adjacency,
    exampleChain, Fin.sum_univ_succ, high]
  all_goals first | ring1 | linear_combination (a / 2) * coupling_sq

theorem odd_eigen (v : Fin 3) :
    complex_network_coupling exampleChain coupling oddMode v = 1 * oddMode v := by
  fin_cases v <;> norm_num [complex_network_coupling, complex_network_adjacency,
    exampleChain, Fin.sum_univ_succ, oddMode]

/-- The choices a = 1 and a = −1 isolate the left and right sources. -/
noncomputable def signal (a : ℂ) (t : ℝ) (v : Fin 3) : ℂ :=
  Complex.exp ((t : ℂ) * (-Complex.I * 0)) * low a v +
  Complex.exp ((t : ℂ) * (-Complex.I * 2)) * high a v +
  Complex.exp ((t : ℂ) * (-Complex.I * 1)) * oddMode v

/-- Each signal solves the continuous network equation at every time. -/
theorem signal_solves (a : ℂ) (t : ℝ) :
    network_schrodinger_at exampleChain coupling (signal a) t := by
  have hl := network_schrodinger_eigenmode exampleChain coupling 0 (low a) (low_eigen a) t
  have hh := network_schrodinger_eigenmode exampleChain coupling 2 (high a) (high_eigen a) t
  have ho := network_schrodinger_eigenmode exampleChain coupling 1 oddMode odd_eigen t
  exact (hl.add hh).add ho

/-- The initial signals have disjoint support at the two ends. -/
theorem initial_sources (v : Fin 3) :
    signal 1 0 v = (if v = 0 then 1 else 0) ∧
    signal (-1) 0 v = (if v = 2 then -1 else 0) := by
  constructor <;> fin_cases v <;> norm_num [signal, low, high, oddMode] <;> ring

/-- Superposition gives a solution for the combined initial state. -/
theorem combined_solves (t : ℝ) :
    network_schrodinger_at exampleChain coupling
      (fun s v => signal 1 s v + signal (-1) s v) t :=
  (signal_solves 1 t).add (signal_solves (-1) t)

/-- The outer amplitudes rotate in opposite phase with a common frequency.
This gives the entire combined trajectory in closed form. -/
theorem combined_trajectory (t : ℝ) (v : Fin 3) :
    signal 1 t v + signal (-1) t v =
      (if v = 0 then Complex.exp ((t : ℂ) * (-Complex.I))
       else if v = 1 then 0 else -Complex.exp ((t : ℂ) * (-Complex.I))) := by
  fin_cases v <;> norm_num [signal, low, high, oddMode] <;> ring

/-- The center is a node for the entire combined trajectory. -/
theorem persistent_node (t : ℝ) :
    signal 1 t 1 + signal (-1) t 1 = 0 := by
  simpa using combined_trajectory t 1

private theorem center_at_half_pi (a : ℂ) :
    signal a (Real.pi / 2) 1 = -(coupling : ℂ) * a := by
  have he : Complex.exp (((Real.pi / 2 : ℝ) : ℂ) * (-Complex.I * 2)) = -1 := by
    rw [show (((Real.pi / 2 : ℝ) : ℂ) * (-Complex.I * 2)) =
        -((Real.pi : ℂ) * Complex.I) by push_cast; ring,
      Complex.exp_neg, Complex.exp_pi_mul_I]
    norm_num
  unfold signal
  rw [he]
  simp [low, high, oddMode]
  ring

/-- Each source alone produces a strictly positive squared magnitude
at the center at π / 2, while their sum there is exactly zero. -/
theorem nontrivial_cancellation :
    Complex.normSq (signal 1 (Real.pi / 2) 1) = 1 / 2 ∧
    Complex.normSq (signal (-1) (Real.pi / 2) 1) = 1 / 2 ∧
    signal 1 (Real.pi / 2) 1 + signal (-1) (Real.pi / 2) 1 = 0 := by
  refine ⟨?_, ?_, persistent_node _⟩
  all_goals
    rw [center_at_half_pi]
    simpa [Complex.normSq_apply, pow_two] using coupling_sq_real

end ChainInterference

section CouplingIndependentModes

/--
Every antisymmetric endpoint configuration on
the three-vertex chain belongs to the kernel
of its adjacency operator.

The endpoint amplitude may be any complex
number. The central vertex has zero amplitude.
-/
theorem exampleChain_antisymmetric_kernel
    (z : ℂ) (v : Fin 3) :
    complex_network_adjacency exampleChain
      (fun w =>
        if w = 0 then z
        else if w = 1 then 0
        else -z) v = 0 := by
  fin_cases v <;>
    norm_num [complex_network_adjacency,
      exampleChain, Fin.sum_univ_succ]

/--
Antisymmetric endpoint configurations on the
three-vertex chain admit a common phase evolution
independently of the coupling strength.

The central vertex remains a persistent node
for every real parameter value.
-/
theorem exampleChain_coupling_independent_mode
    (κ : ℝ) (z : ℂ) (t : ℝ) :
    network_schrodinger_at exampleChain κ
      (fun s v =>
        Complex.exp ((s : ℂ) * (-Complex.I)) *
          (if v = 0 then z
           else if v = 1 then 0
           else -z)) t := by
  exact network_schrodinger_adjacency_kernel_mode
    exampleChain κ
    (fun w =>
      if w = 0 then z
      else if w = 1 then 0
      else -z)
    (exampleChain_antisymmetric_kernel z) t

end CouplingIndependentModes

end StandingWave
